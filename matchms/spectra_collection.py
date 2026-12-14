import logging
import os
from collections.abc import Generator, Iterable, Iterator, Sequence
from functools import cached_property
from typing import Any, Self, overload
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.sparse import csr_array, vstack
from matchms.exporting import save_as_json, save_as_mgf, save_as_msp, save_as_parquet
from matchms.metadata_collection import (
    MetadataCollection,
    harmonize_metadata_collection_columns,
    harmonize_metadata_types,
)
from matchms.spectrum import Spectrum
from .fragment_collection import CSRFragmentCollection, FragmentCollection
from .hashing import compute_combined_hashes


logger = logging.getLogger("matchms")
MzSelector = slice | list[int] | npt.NDArray[Any]
RowSelector = slice | list[int] | list[bool] | npt.NDArray[Any] | pd.Series


class SpectraCollection(Sequence[Spectrum]):
    """Central collection object for matchms spectra datasets.

    A ``SpectraCollection`` stores many spectra in a synchronized, table-like
    representation. It separates spectrum-level metadata from peak data while
    preserving a shared row order between both components.

    This class synchronizes:

    - metadata, tabular data kept internally as pandas ``DataFrame``
    - fragments, stored in a fragment backend, currently ``CSRFragmentCollection``

    Rows correspond to spectra. Metadata row ``i`` and fragment row ``i`` always
    describe the same spectrum. Operations such as slicing, filtering, sorting,
    dropping, and deduplication are applied to both metadata and fragments so that
    this alignment is preserved.

    Compared with a plain ``list[Spectrum]``, this representation is intended to
    support efficient collection-level operations, including metadata-based
    filtering, fragment-based filtering, m/z range slicing, sorting, hashing, and
    summary statistics.

    Individual rows can still be accessed as regular ``Spectrum`` objects. These
    objects are reconstructed from the stored metadata row and the corresponding
    fragment row.

    Notes
    -----
    The fragment backend may use an internal representation that differs from the
    original input spectra. In particular, the default CSR backend stores fragments
    as a binned sparse matrix. Reconstructed spectra therefore contain m/z values
    derived from the backend representation, for example bin centers, rather than
    necessarily the exact original input m/z values.

    The central invariant of this class is:

    ``len(metadata) == len(fragments) == n_spectra``

    and for every row index ``i``:

    ``metadata.iloc[i]`` corresponds to ``fragments.get_row(i)``.

    Direct modifications of internal metadata or fragment storage should be avoided.
    Use collection-level methods such as ``filter``, ``sort``, ``drop``, and
    ``add_metadata`` to preserve row alignment and invalidate cached values
    correctly.
    """

    def __init__(
        self,
        spectra: list[Spectrum] | Generator[Spectrum, None, None],
        mz_precision=0.000001,
    ):
        spectra = list(spectra)

        if not spectra:
            raise ValueError("Spectra must contain at least one Spectrum.")

        self.mz_precision = mz_precision
        self._metadata = self._construct_metadata(spectra)
        self._fragments = self._construct_fragments(spectra)

        if len(self._metadata) != self._fragments.shape[0]:
            raise ValueError("Spectra Metadata/Fragments mismatch.")

    @classmethod
    def _from_metadata_and_fragments(
        cls,
        metadata: pd.DataFrame | pd.Series,
        fragments: FragmentCollection,
        mz_precision: float,
    ) -> Self:
        if isinstance(metadata, pd.Series):
            metadata = metadata.to_frame().T

        obj = cls.__new__(cls)
        obj.mz_precision = mz_precision
        obj._metadata = metadata.reset_index(drop=True)
        obj._fragments = fragments
        return obj

    @classmethod
    def concat(cls, collections: Iterable[Self]) -> Self:
        """Concatenate two or more SpectraCollection objects.

        Metadata columns are combined by column name. Columns that are absent
        from one input collection are filled with missing values (``NaN``) by
        pandas during concatenation. Fragment rows are appended in the same
        order as the input collections.

        All input collections must use the same ``mz_precision`` so that their
        fragment bin coordinates refer to the same m/z grid. Currently,
        concatenation is implemented for ``CSRFragmentCollection`` backends.
        """
        collections = list(collections)

        if len(collections) < 2:
            raise ValueError("Need at least two SpectraCollection objects to concatenate.")

        for collection in collections:
            if not isinstance(collection, cls):
                raise TypeError(f"All objects must be SpectraCollection instances, but got {type(collection)}.")

        first = collections[0]
        mz_precision = first.mz_precision

        for collection in collections:
            if collection.mz_precision != mz_precision:
                raise ValueError(
                    "All SpectraCollection objects must have identical mz_precision "
                    f"values. Got {mz_precision} and {collection.mz_precision}."
                )
            if not isinstance(collection.fragments, CSRFragmentCollection):
                raise TypeError(
                    "SpectraCollection.concat currently supports only CSRFragmentCollection fragment backends."
                )

        first_fragments = first.fragments
        for collection in collections[1:]:
            fragments = collection.fragments
            if fragments.mz_rounding != first_fragments.mz_rounding:
                raise ValueError("All SpectraCollection objects must have identical fragment mz_rounding settings.")
            if fragments.index_dtype != first_fragments.index_dtype:
                raise ValueError("All SpectraCollection objects must have identical fragment index_dtype settings.")

        metadata = pd.concat(
            [collection._metadata for collection in collections],
            axis=0,
            ignore_index=True,
            sort=False,
        )

        n_bins = max(collection.fragments.n_bins for collection in collections)
        arrays = [cls._pad_fragment_array(collection.fragments.array, n_bins) for collection in collections]
        fragments_array = vstack(arrays, format="csr")
        fragments = first_fragments.from_array(
            fragments_array,
            mz_precision=first_fragments.mz_precision,
            mz_rounding=first_fragments.mz_rounding,
            index_dtype=first_fragments.index_dtype,
        )

        return cls._from_metadata_and_fragments(
            metadata=metadata,
            fragments=fragments,
            mz_precision=mz_precision,
        )

    @staticmethod
    def _pad_fragment_array(array: csr_array, n_bins: int) -> csr_array:
        """Return ``array`` with the same rows and ``n_bins`` columns."""
        if array.shape[1] == n_bins:
            return array
        if array.shape[1] > n_bins:
            raise ValueError("Cannot pad fragment array to fewer bins.")
        coo = array.tocoo()
        return csr_array((coo.data, (coo.row, coo.col)), shape=(array.shape[0], n_bins))

    def _construct_fragments(self, spectra: list):
        return CSRFragmentCollection(spectra, mz_precision=self.mz_precision)

    def _construct_metadata(self, spectra):
        records = [spectrum.metadata for spectrum in spectra]
        metadata = pd.DataFrame.from_records(records)

        if len(metadata) == 0:
            metadata = pd.DataFrame(index=np.arange(len(spectra)))

        metadata = harmonize_metadata_collection_columns(metadata)
        metadata = harmonize_metadata_types(metadata)

        return metadata.reset_index(drop=True)

    @property
    def metadata(self) -> pd.DataFrame:
        return MetadataCollection(self._metadata, self)

    @property
    def fragments(self) -> FragmentCollection:
        return self._fragments

    @property
    def n_spectra(self):
        return self._fragments.shape[0]

    @property
    def n_metadata_columns(self):
        return self._metadata.shape[1]

    @property
    def n_bins(self):
        return self._fragments.shape[1]

    def _normalize_row_selection(self, idx):
        """Normalize row selection to integer indices or a scalar int."""
        if isinstance(idx, int | np.integer):
            return int(idx)

        if isinstance(idx, slice):
            return np.arange(len(self))[idx]

        arr = np.asarray(idx)
        if arr.dtype.kind in "US":
            raise TypeError(
                f"Spectra are selected by position, not by name: {idx!r}. Use an int, a slice, "
                "a list of ints or a boolean mask. Use collection.metadata[name] to get a metadata column."
            )
        if arr.dtype == bool:
            if arr.shape[0] != len(self):
                raise ValueError(
                    f"Shape of row selector ({arr.shape[0]}) does not fit Items in SpectraCollection ({len(self)})."
                )
            return np.nonzero(arr)[0]

        return arr.astype(np.int64)

    def _spectrum_from_row(self, idx: int) -> Spectrum:
        mz, intensities = self._fragments.get_row(int(idx))
        return Spectrum(
            mz=mz,
            intensities=intensities,
            metadata=MetadataCollection.row_to_dict(self._metadata.iloc[int(idx)]),
            metadata_harmonization=False,
        )

    @overload
    def __getitem__(self, idx: int | np.integer) -> Spectrum: ...
    @overload
    def __getitem__(self, idx: RowSelector) -> Self: ...
    @overload
    def __getitem__(self, idx: tuple[RowSelector, MzSelector]) -> Self: ...
    @overload
    def __getitem__(self, idx: tuple[int | np.integer, MzSelector]) -> Spectrum: ...

    def __getitem__(self, idx):
        # 2D slicing: rows + mz-range
        if isinstance(idx, tuple):
            if len(idx) != 2:
                raise IndexError("Expected at most two indexers: rows, mz-range")

            row_sel, mz_sel = idx

            # scalar row + mz slice -> one Spectrum
            if isinstance(row_sel, int | np.integer):
                row_idx = int(row_sel)
                new_fragments = self._fragments[[row_idx], mz_sel]
                mz, intensities = new_fragments.get_row(0)
                return Spectrum(
                    mz=mz,
                    intensities=intensities,
                    metadata=MetadataCollection.row_to_dict(self._metadata.iloc[row_idx]),
                    metadata_harmonization=False,
                )

            row_indices = self._normalize_row_selection(row_sel)
            new_metadata = self._metadata.iloc[row_indices].reset_index(drop=True)
            new_fragments = self._fragments[row_indices, mz_sel]

            return self.__class__._from_metadata_and_fragments(
                metadata=new_metadata,
                fragments=new_fragments,
                mz_precision=self.mz_precision,
            )

        # scalar row -> one Spectrum
        if isinstance(idx, int | np.integer):
            return self._spectrum_from_row(int(idx))

        # row-only selection -> SpectraCollection
        indices = self._normalize_row_selection(idx)
        target = self.copy()
        return target._reorder(indices)

    def __iter__(self) -> Iterator[Spectrum]:
        for i in range(self._fragments.shape[0]):
            yield self[i]

    def __len__(self) -> int:
        return self._fragments.shape[0]

    def __repr__(self) -> str:
        return (
            f"SpectraCollection(n_spectra={len(self)}, "
            f"n_metadata_columns={self._metadata.shape[1]}, "
            f"fragments={self._fragments!r})"
        )

    def __str__(self):
        return self.__repr__()

    @cached_property
    def spectra_hashes(self):
        return compute_combined_hashes(self.fragment_hashes, self.metadata_hashes)

    @cached_property
    def fragment_hashes(self):
        return self._fragments.fragment_hashes

    @cached_property
    def metadata_hashes(self):
        return pd.util.hash_pandas_object(self._metadata, index=False).tolist()

    def add_metadata(self, data, col_name: str = None, overwrite: bool = False):
        # TODO: must contain same sorting as present spectra/metadata. Add class bool flag, if data has been sorted?
        if isinstance(data, pd.DataFrame):
            new_metadata = data.copy()
        elif isinstance(data, pd.Series):
            col_name = col_name or data.name
            if col_name is None:
                raise ValueError("Series must have a name or 'col_name' must be provided.")
            new_metadata = pd.DataFrame({col_name: data})
        elif isinstance(data, list):
            if col_name is None:
                raise ValueError("'col_name' must be provided.")
            new_metadata = pd.DataFrame({col_name: data})
        elif isinstance(data, dict):
            for v in data.values():
                if not isinstance(v, list):
                    raise TypeError("When data is a dict, values must be of type list.")
            new_metadata = pd.DataFrame(data)
        else:
            raise TypeError("Data must be pd.DataFrame, pd.Series, list, or dict of lists.")

        if new_metadata.shape[0] != len(self):
            raise ValueError("New metadata does not match length of existing metadata entries.")

        overlap = self._metadata.columns.intersection(new_metadata.columns)
        if not overlap.empty:
            if not overwrite:
                raise ValueError(f"Columns already exist: {list(overlap)}. Set overwrite to True to replace values.")

            self._metadata = self._metadata.drop(columns=overlap)

        new_metadata = new_metadata.reset_index(drop=True)
        self._metadata = pd.concat(
            [self._metadata.reset_index(drop=True), new_metadata],
            axis=1,
        )
        self._metadata = harmonize_metadata_types(self._metadata)

        self._clear_cache(["metadata_hashes", "spectra_hashes"])

    def drop_metadata(
        self,
        columns: str | list[str],
        inplace: bool = False,
        errors: str = "raise",
    ):
        """Remove one or more metadata columns.

        Spectrum fragments and the number/order of spectra are left unchanged.

        Parameters
        ----------
        columns
            Metadata column name or list of column names to remove.
        inplace
            If True, modify this collection and return None. If False, return a
            new collection with the selected metadata columns removed.
        errors
            Error handling passed to :meth:`pandas.DataFrame.drop`. Use
            ``"raise"`` (default) to raise a KeyError for missing columns or
            ``"ignore"`` to silently skip them.

        Returns
        -------
        SpectraCollection or None
            A new collection if ``inplace=False``; otherwise None.
        """
        target = self if inplace else self.copy()
        target._metadata = target._metadata.drop(columns=columns, errors=errors)
        target._clear_cache(["metadata_hashes", "spectra_hashes"])

        return None if inplace else target

    def harmonize_metadata_columns(self, inplace: bool = False):
        """Harmonize metadata column names to matchms key style.

        Parameters
        ----------
        inplace
            If True, modify this collection and return None. Otherwise return a
            harmonized copy.
        """
        target = self if inplace else self.copy()

        target._metadata = harmonize_metadata_collection_columns(target._metadata).reset_index(drop=True)
        target._clear_cache(["metadata_hashes", "spectra_hashes"])

        return None if inplace else target

    def harmonize_metadata_types(
        self,
        strict_harmonize: bool = False,
        inplace: bool = False,
    ):
        """Harmonize known metadata value types.

        Parameters
        ----------
        strict_harmonize
            If False, only attempt cheap column-wise dtype conversion for known
            numeric metadata fields. If True, additionally apply the same row-wise
            semantic harmonization used by :class:`~matchms.metadata.Metadata`.
        inplace
            If True, modify this collection and return None. Otherwise return a
            harmonized copy.
        """
        target = self if inplace else self.copy()

        target._metadata = harmonize_metadata_types(
            target._metadata,
            strict_harmonize=strict_harmonize,
        ).reset_index(drop=True)

        target._clear_cache(["metadata_hashes", "spectra_hashes"])

        return None if inplace else target

    def _reorder(self, indices: np.ndarray):
        self._fragments = self._fragments.take(indices)
        self._metadata = self._metadata.iloc[indices].reset_index(drop=True)
        self._clear_cache()

        return self

    def sort(self, by: str | list[str], on: str = "metadata", inplace: bool = False, **kwargs):
        """
        Sorts SpectraCollection (fragments AND metadata) by either metadata keyword(s) or fragment function.

        Parameters:
        -----------
        by : str | list[str]
            Either metadata column name or method name in FragmentsProxy (e.g., 'sum').
        on : str
            'metadata' (Standard) or 'fragments'.
        inplace : bool
            Will return a new, sorted SpectraCollection, if True and the same, sorted if False. Defaults to False.
        """
        target = self if inplace else self.copy()
        ascending = kwargs.get("ascending", True)

        if on == "fragments":
            if not hasattr(target.fragments, str(by)):
                raise NotImplementedError(f"'Sorting method {by}' is not implemented in FragmentsProxy.")

            method = getattr(target.fragments, str(by))
            sort_values = method(axis=1)

            new_indices = np.argsort(sort_values)
            if not ascending:
                new_indices = new_indices[::-1]

        elif on == "metadata":
            sorted_df = target._metadata.sort_values(by=by, **kwargs)
            new_indices = sorted_df.index.values

        else:
            raise ValueError("Parameter 'on' must be either 'metadata' or 'fragments'.")

        target._reorder(new_indices)

        return None if inplace else target

    def filter(self, mask: np.ndarray | pd.Series | list[bool], inplace: bool = False):
        """Keep spectra selected by a boolean mask.

        Both metadata rows and fragment rows are filtered together, preserving
        their alignment. The mask must have the same length as the collection.

        Parameters
        ----------
        mask
            One-dimensional boolean array, pandas Series or list. Rows with
            ``True`` are retained; rows with ``False`` are removed.
        inplace
            If True, modify this collection and return None (default: False).

        Returns
        -------
        SpectraCollection or None
            A filtered collection when ``inplace=False``, otherwise None.

        Raises
        ------
        ValueError
            If the length of ``mask`` differs from the collection length.

        Examples
        --------
        Filter by metadata::

            filtered = collection.filter(collection.metadata["ms_level"] == 2)

        Filter by fragment intensity::

            collection.filter(collection.fragments.sum(axis=1) > 500, inplace=True)
        """
        if isinstance(mask, pd.Series):
            mask = mask.values
        mask = np.asanyarray(mask, dtype=bool)

        if mask.shape[0] != len(self):
            raise ValueError(
                f"Shape of filter mask ({mask.shape[0]}) does not fit Items in SpectraCollection ({len(self)})."
            )

        target = self if inplace else self.copy()

        keep_indices = np.nonzero(mask)[0]
        target._reorder(keep_indices)

        return None if inplace else target

    def apply_to_metadata_rows(
        self,
        func,
        *args,
        row_mask=None,
        inplace: bool = False,
        drop_missing_updates: bool = True,
        **kwargs,
    ):
        """Apply a metadata function to selected rows and merge the result back.

        This is a convenience wrapper around ``self.metadata.apply_to_rows``.
        It only modifies metadata and does not change fragments.
        """
        target = self if inplace else self.copy()
        result_metadata = self.metadata.apply_to_rows(
            func,
            *args,
            row_mask=row_mask,
            inplace=inplace,
            drop_missing_updates=drop_missing_updates,
            **kwargs,
        )

        if inplace:
            self._metadata = harmonize_metadata_types(self._metadata)
            self._clear_cache(["metadata_hashes", "spectra_hashes"])
            return None

        target._metadata = harmonize_metadata_types(pd.DataFrame(result_metadata)).reset_index(drop=True)

        target._clear_cache(["metadata_hashes", "spectra_hashes"])
        return target

    def _clear_cache(self, keys: list[str] = None):
        if keys is None:
            keys = ["metadata_hashes", "fragment_hashes", "spectra_hashes"]

        for key in keys:
            self.__dict__.pop(key, None)

    def drop(self, indices: list[int] | np.ndarray, inplace: bool = False):
        """
        Removes specified rows (spectra) from both fragments and metadata.

        Parameters:
        -----------
        indices : list[int] | np.ndarray
            Indices of the rows to remove.
        inplace : bool
            Will return a new :class:`~matchms.spectra_collection.SpectraCollection`, if True
            and the same if False. Defaults to False.
        """
        target = self if inplace else self.copy()

        all_indices = np.arange(len(target))
        keep_mask = ~np.isin(all_indices, indices)

        target._fragments = target._fragments.filter(keep_mask)
        target._metadata = target._metadata.iloc[keep_mask].reset_index(drop=True)

        target._clear_cache()

        return None if inplace else target

    def drop_empty_spectra(self, inplace: bool = False):
        """
        Removes spectra without peaks.

        Parameters:
        -----------
        inplace : bool
            Will return a new :class:`~matchms.spectra_collection.SpectraCollection`,
            if True and the same if False. Defaults to False.
        """
        peaks_per_row = self._fragments.count(axis=1)
        empty_indices = np.nonzero(peaks_per_row == 0)[0]

        if len(empty_indices) > 0:
            return self.drop(empty_indices, inplace=inplace)

        return self if inplace else self.copy()

    def drop_duplicates(self, inplace: bool = False):
        """
        Drops duplicates by spectra hashes.

        Parameters:
        -----------
        inplace : bool
            Will return a new :class:`~matchms.spectra_collection.SpectraCollection`, if True
            and the same if False. Defaults to False.
        """
        _, unique_indices = np.unique(self.spectra_hashes, return_index=True)

        all_indices = np.arange(len(self.spectra_hashes))
        duplicate_indices = np.setdiff1d(all_indices, unique_indices)

        return self.drop(duplicate_indices, inplace=inplace)

    def copy(self):
        new_spec = self.__class__.__new__(self.__class__)
        new_spec.mz_precision = self.mz_precision
        new_spec._metadata = self._metadata.copy()
        new_spec._fragments = self._fragments.copy()

        return new_spec

    def mz_to_bin(self, mz: np.ndarray | float) -> np.ndarray:
        """
        Convert mz values into bins.

        Uses the mz_precision of SpectraCollection and maps mz values into integer bins by flooring them.

        Parameters
        ----------
        mz
            The mz values to bin.

        Returns
        -------
        np.ndarray
            Bin indices as np.int64.
        """
        return self._fragments.mz_to_bin(mz)

    def bin_to_mz(self, bin_idx: np.ndarray | int) -> np.ndarray:
        """
        Convert bin indices to mz values.

        Uses the mz_precision of SpectraCollection and calculates the mz value at the center of the bin.

        Parameters
        ----------
        bin_idx
            Bin indices/columns to convert.

        Returns
        -------
        np.ndarray
            The mz values at the center of specified bins.
        """
        return self._fragments.bin_to_mz(bin_idx)

    def to_json(
        self,
        file: str,
        export_style: str = "matchms",
        append: bool = False,
    ) -> None:
        """Export the spectra collection to a JSON file.

        Parameters
        ----------
        file
            Path to the output file.
        export_style
            Metadata key style used during export. One of ``"matchms"``,
            ``"massbank"``, ``"nist"``, ``"riken"``, or ``"gnps"``.
            Default is ``"matchms"``.
        append
            JSON export does not support appending. If ``True``, a
            ``ValueError`` is raised.
        """
        self._check_export_file(file, append=append, allowed_append_types=())

        if append:
            raise ValueError("Appending is not supported for JSON export.")

        save_as_json(list(self), file, export_style)

    def to_mgf(
        self,
        file: str,
        export_style: str = "matchms",
        append: bool = False,
    ) -> None:
        """Export the spectra collection to an MGF file.

        Parameters
        ----------
        file
            Path to the output file.
        export_style
            Metadata key style used during export. One of ``"matchms"``,
            ``"massbank"``, ``"nist"``, ``"riken"``, or ``"gnps"``.
            Default is ``"matchms"``.
        append
            If ``True``, append to an existing file. Default is ``False``.
        """
        self._check_export_file(file, append=append, allowed_append_types=("mgf",))

        mode = "a" if append else "w"
        save_as_mgf(list(self), file, export_style, file_mode=mode)

    def to_msp(
        self,
        file: str,
        export_style: str = "matchms",
        append: bool = False,
    ) -> None:
        """Export the spectra collection to an MSP file.

        Parameters
        ----------
        file
            Path to the output file.
        export_style
            Metadata key style used during export. One of ``"matchms"``,
            ``"massbank"``, ``"nist"``, ``"riken"``, or ``"gnps"``.
            Default is ``"matchms"``.
        append
            If ``True``, append to an existing file. Default is ``False``.
        """
        self._check_export_file(file, append=append, allowed_append_types=("msp",))

        mode = "a" if append else "w"
        save_as_msp(list(self), file, style=export_style, file_mode=mode)

    def to_parquet(
        self,
        file: str,
        *,
        mz_column: str = "mz",
        intensity_column: str = "intensities",
        metadata_columns: list[str] | None = None,
        compression: str | None = "zstd",
        append: bool = False,
        **write_table_kwargs,
    ) -> None:
        """Export the spectra collection to a Parquet file.

        Parameters
        ----------
        file
            Path to the output file.
        mz_column
            Name of the fragment m/z list column.
        intensity_column
            Name of the fragment intensity list column.
        metadata_columns
            Optional subset of metadata columns to export.
        compression
            Parquet compression codec. Default is ``"zstd"``.
        append
            Parquet export does not support appending. If ``True``, a
            ``ValueError`` is raised.
        **write_table_kwargs
            Additional keyword arguments passed to
            ``pyarrow.parquet.write_table``.
        """
        self._check_export_file(file, append=append, allowed_append_types=())

        if append:
            raise ValueError("Appending is not supported for Parquet export.")

        save_as_parquet(
            self,
            file,
            mz_column=mz_column,
            intensity_column=intensity_column,
            metadata_columns=metadata_columns,
            compression=compression,
            **write_table_kwargs,
        )

    @staticmethod
    def _check_export_file(
        file: str,
        append: bool,
        allowed_append_types: tuple[str, ...],
    ) -> None:
        """Validate output file path and append settings."""
        ftype = os.path.splitext(file)[1].lower()[1:]

        if os.path.exists(file) and not append:
            raise FileExistsError(f"The specified file: {file} already exists.")

        if append and ftype not in allowed_append_types:
            raise ValueError(f"{ftype} isn't supported for when `append` is True")

    def describe(self) -> pd.DataFrame:
        """
        Generate descriptive statistics for the spectra collection.

        Calculates key metrics for spectra collection,
        including peak counts, total ion intensity, average m/z, and Shannon
        entropy based on peak intensities. It then computes summary statistics
        (count, mean, std, min, max, etc.) for the entire collection.

        Returns
        -------
        pandas.DataFrame
            Descriptive statistics for the peak counts, summed intensities,
            and Shannon intensity entropy across the spectra collection.
            The result has the standard pandas ``describe()`` statistic rows.
        """
        peak_counts = self._fragments.count(axis=1)
        intensity_sums = np.asarray(self._fragments.sum(axis=1)).flatten()

        entropies = np.zeros(len(self))
        for i in range(len(self)):
            _, row_int = self._fragments.get_row(i)
            if len(row_int) > 0:
                # Shannon Entropy: p_i = I_i / sum(I)
                p = row_int / np.sum(row_int)
                entropies[i] = -np.sum(p * np.log(p + 1e-12))
            else:
                entropies[i] = np.nan

        stats = pd.DataFrame(
            {
                "peak_counts": peak_counts,
                "intensity_sums": intensity_sums,
                "intensity_entropy": entropies,
            }
        ).describe()

        stats.attrs["label"] = "SpectraCollection Describe"
        stats.attrs["num_spectra"] = len(self)

        # Represent values in Jupyter nicely
        def _repr_html_():
            return stats.style.format(
                {"peak_counts": "{:,.2f}", "intensity_sums": "{:,.0f}", "intensity_entropy": "{:.2f}"}
            ).to_html()

        stats._repr_html_ = _repr_html_

        return stats
