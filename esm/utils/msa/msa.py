from __future__ import annotations

import dataclasses
import string
from dataclasses import dataclass
from functools import cached_property
from itertools import islice
from typing import Any, Sequence

import numpy as np
from Bio import SeqIO
from scipy.spatial.distance import cdist

from esm.utils.misc import slice_any_object
from esm.utils.msa.filter_sequences import greedy_select_indices, hhfilter
from esm.utils.parsing import FastaEntry, read_sequences, write_sequences
from esm.utils.sequential_dataclass import SequentialDataclass
from esm.utils.system import PathOrBuffer

REMOVE_A3M_INSERTION_TRANSLATION = str.maketrans(
    dict.fromkeys(string.ascii_lowercase + ".")
)


def remove_insertions_from_sequence(seq: str) -> str:
    return seq.translate(REMOVE_A3M_INSERTION_TRANSLATION)


def is_a3m_insertion(ch: str) -> bool:
    """True for an a3m insertion character (a lowercase letter or ``.``)."""
    return ch == "." or ch.islower()


def _as_index(indices: Sequence[int] | np.ndarray | slice) -> np.ndarray | slice:
    """Indices numpy will accept, so an empty selection still indexes."""
    if isinstance(indices, slice):
        return indices
    return np.asarray(indices, dtype=int)


def a3m_deletion_counts(seq: str) -> np.ndarray:
    """Per-match-column count of preceding inserted residues (lowercase letters).

    Each insertion run is accumulated into the next match column. Vectorized over the
    sequence: encode to bytes, count lowercase insertions, and difference their
    cumsum at match positions. Returns an int array of length = number of match columns.
    """
    codes = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    is_residue_insertion = (codes >= ord("a")) & (codes <= ord("z"))
    is_insertion = is_residue_insertion | (codes == ord("."))
    insertions_before = np.concatenate(([0], np.cumsum(is_residue_insertion)))
    match_positions = np.nonzero(~is_insertion)[0]
    return np.diff(insertions_before[match_positions], prepend=0)


def stack_a3m_deletion_counts(sequences: Sequence[str]) -> np.ndarray | None:
    """Per-row :func:`a3m_deletion_counts`, stacked, or None for an empty alignment.

    Raises on a ragged alignment, where the rows disagree on how many match columns
    they describe.
    """
    if len(sequences) == 0:
        return None
    first = a3m_deletion_counts(sequences[0])
    # Filled row by row
    out = np.empty((len(sequences), len(first)), dtype=np.float32)
    out[0] = first
    for index in range(1, len(sequences)):
        row = a3m_deletion_counts(sequences[index])
        if len(row) != out.shape[1]:
            raise ValueError(
                "A3M match-column count mismatch. "
                f"Expected: {out.shape[1]}, Received: {len(row)}"
            )
        out[index] = row
    return out


@dataclass(frozen=True)
class MSA(SequentialDataclass):
    """Object-oriented interface to an MSA.

    Args:
        sequences (list[str]): List of protein sequences
        headers (list[str]): List of headers describing the sequences

    """

    entries: list[FastaEntry]
    deletions: np.ndarray | None = dataclasses.field(default=None, compare=False)

    @cached_property
    def sequences(self) -> list[str]:
        return [entry.sequence for entry in self.entries]

    @cached_property
    def headers(self) -> list[str]:
        return [entry.header for entry in self.entries]

    def __repr__(self):
        return (
            f"MSA({self.entries[0].header}: Depth={self.depth}, Length={self.seqlen})"
        )

    def to_fast_msa(self) -> FastMSA:
        return FastMSA(self.array, self.headers)

    @classmethod
    def from_a3m(
        cls,
        path: PathOrBuffer,
        remove_insertions: bool = False,
        max_sequences: int | None = None,
    ) -> MSA:
        entries = []
        # Only kept when the insertions are about to be stripped out of `entries`,
        # since they are what the counts are derived from.
        stripped_from: list[str] = []
        for header, raw in islice(read_sequences(path), max_sequences):
            if remove_insertions:
                stripped_from.append(raw)
                entries.append(FastaEntry(header, remove_insertions_from_sequence(raw)))
            else:
                entries.append(FastaEntry(header, raw))
        counted_from = (
            stripped_from if remove_insertions else [e.sequence for e in entries]
        )
        return cls(entries, deletions=stack_a3m_deletion_counts(counted_from))

    def to_a3m(self, path: PathOrBuffer) -> None:
        write_sequences(self.entries, path)

    @classmethod
    def from_stockholm(
        cls,
        path: PathOrBuffer,
        remove_insertions: bool = True,
        max_sequences: int | None = None,
    ) -> MSA:
        entries = []
        for record in islice(SeqIO.parse(path, "stockholm"), max_sequences):
            header = f"{record.id} {record.description}"
            seq = str(record.seq)
            if entries:
                assert len(seq) == len(entries[0].sequence), (
                    f"Sequence length mismatch. Expected: {len(entries[0].sequence)}, Received: {len(seq)}"
                )
            entries.append(FastaEntry(header, seq))
        msa = cls(entries)
        if remove_insertions:
            keep_inds = [i for i, aa in enumerate(msa.query) if aa != "-"]
            msa = msa.select_positions(keep_inds)
        return msa

    def to_bytes(self) -> bytes:
        version = 1
        version_bytes = version.to_bytes(1, "little")
        seqlen_bytes = self.seqlen.to_bytes(4, "little")
        depth_bytes = self.depth.to_bytes(4, "little")
        array_bytes = self.array.tobytes()
        header_bytes = "\n".join(entry.header for entry in self.entries).encode()
        all_bytes = (
            version_bytes + seqlen_bytes + depth_bytes + array_bytes + header_bytes
        )
        return all_bytes

    @classmethod
    def from_bytes(cls, data: bytes) -> MSA:
        version_bytes, seqlen_bytes, depth_bytes, data = (
            data[:1],
            data[1:5],
            data[5:9],
            data[9:],
        )
        version = int.from_bytes(version_bytes, "little")
        if version != 1:
            raise ValueError(f"Unsupported version: {version}")
        seqlen = int.from_bytes(seqlen_bytes, "little")
        depth = int.from_bytes(depth_bytes, "little")
        array_bytes, header_bytes = data[: seqlen * depth], data[seqlen * depth :]
        array = np.frombuffer(array_bytes, dtype="|S1")
        array = array.reshape(depth, seqlen)
        headers = header_bytes.decode().split("\n")
        # Sometimes the separation is two newlines, which results in an empty header.
        headers = [header for header in headers if header]
        # If all headers were empty (e.g., saved from from_sequences), use empty headers
        if len(headers) == 0 and depth > 0:
            headers = [""] * depth
        entries = [
            FastaEntry(header, b"".join(row).decode())
            for header, row in zip(headers, array)
        ]
        return cls(entries)

    @classmethod
    def from_sequences(
        cls, sequences: list[str], remove_insertions: bool = False
    ) -> MSA:
        if remove_insertions:
            # Carry the counts, as from_a3m does: stripping without them discards the
            # deletion features the folding models consume.
            return cls(
                [
                    FastaEntry("", remove_insertions_from_sequence(seq))
                    for seq in sequences
                ],
                deletions=stack_a3m_deletion_counts(sequences),
            )
        return cls([FastaEntry("", seq) for seq in sequences])

    def state_dict(self, json_serializable: bool = False) -> dict[str, Any]:
        """Serialize for the Forge wire / storage (mirrors ``ProteinComplex``).

        ``deletions`` carries the per-(row, match-column) a3m deletion counts (set by
        :meth:`from_a3m`) alongside the sequences, so the feature survives when
        ``remove_insertions=True`` strips lowercase insertions. With
        ``json_serializable=True`` the array is returned as a list.
        """
        dct: dict[str, Any] = {"sequences": self.sequences}
        if self.deletions is not None:
            dct["deletions"] = (
                self.deletions.tolist() if json_serializable else self.deletions
            )
        if any(self.headers):
            dct["headers"] = self.headers
        return dct

    @classmethod
    def from_state_dict(cls, dct: dict[str, Any]) -> MSA:
        """Inverse of :meth:`state_dict`; sequences and (when present) headers are taken
        verbatim."""
        deletions = dct.get("deletions")
        sequences = dct["sequences"]
        headers = dct.get("headers") or ["" for _ in sequences]
        return cls(
            entries=[FastaEntry(h, seq) for h, seq in zip(headers, sequences)],
            deletions=None
            if deletions is None
            else np.asarray(deletions, dtype=np.float32),
        )

    def to_sequence_bytes(self) -> bytes:
        """Stores ONLY SEQUENCES in array format as bytes. Header information will be lost."""
        seqlen_bytes = self.seqlen.to_bytes(4, "little")
        array_bytes = self.array.tobytes()
        all_bytes = seqlen_bytes + array_bytes
        return all_bytes

    @classmethod
    def from_sequence_bytes(cls, data: bytes) -> MSA:
        seqlen_bytes, array_bytes = data[:4], data[4:]
        seqlen = int.from_bytes(seqlen_bytes, "little")
        array = np.frombuffer(array_bytes, dtype="|S1")
        array = array.reshape(-1, seqlen)
        entries = [FastaEntry("", b"".join(row).decode()) for row in array]
        return cls(entries)

    @property
    def depth(self) -> int:
        return len(self.entries)

    @property
    def seqlen(self) -> int:
        # 0 for an empty alignment, matching `depth`
        return len(self.entries[0].sequence) if self.entries else 0

    @cached_property
    def array(self) -> np.ndarray:
        return np.array([list(seq) for seq in self.sequences], dtype="|S1")

    @property
    def query(self) -> str:
        return self.entries[0].sequence

    def _aligned_deletions(self) -> np.ndarray | None:
        """``deletions`` if it is row/column-aligned with the sequences, else None.

        Misalignment means the sequences still carry insertions (length !=
        match-column count), so the stored deletions no longer describe them."""
        if self.deletions is None:
            return None
        if self.depth == 0:
            return self.deletions if self.deletions.shape[0] == 0 else None
        if self.deletions.shape != (self.depth, self.seqlen):
            return None
        return self.deletions

    def _select_deletion_columns(self, indices) -> np.ndarray | None:
        """Column-subselect ``deletions`` to match a position subselect, or None
        when ``deletions`` is not column-aligned with the sequences (e.g. the
        sequences still carry insertions, so length != match-column count)."""
        if self.deletions is None:
            return None
        if self.depth > 0 and self.deletions.shape[1] != self.seqlen:
            return None
        return self.deletions[:, _as_index(indices)]

    def select_sequences(self, indices: Sequence[int] | np.ndarray) -> MSA:
        """Subselect rows of the MSA."""
        entries = [self.entries[idx] for idx in indices]
        deletions = (
            None if self.deletions is None else self.deletions[_as_index(indices)]
        )
        return dataclasses.replace(self, entries=entries, deletions=deletions)

    def select_positions(self, indices: Sequence[int] | np.ndarray) -> MSA:
        """Subselect columns of the MSA."""
        entries = [
            FastaEntry(header, "".join(seq[idx] for idx in indices))
            for header, seq in self.entries
        ]
        return dataclasses.replace(
            self, entries=entries, deletions=self._select_deletion_columns(indices)
        )

    def __getitem__(self, indices: int | list[int] | slice | np.ndarray):
        if isinstance(indices, int):
            indices = [indices]

        entries = [
            FastaEntry(header, slice_any_object(seq, indices))
            for header, seq in self.entries
        ]
        return dataclasses.replace(
            self, entries=entries, deletions=self._select_deletion_columns(indices)
        )

    def __len__(self):
        return self.seqlen

    def greedy_select(self, num_seqs: int, mode: str = "max") -> MSA:
        """Greedily select sequences that either maximize or minimize hamming distance.

        Algorithm proposed in the MSA Transformer paper. Starting from the query sequence,
        iteratively add sequences to the list with the maximum (minimum) average Hamming
        distance to the existing set of sequences.

        Args:
            num_seqs (int): Number of sequences to select.
            mode (str): Whether to maximize or minimize diversity. DO NOT pick 'min' unless
                you're doing it to prove a point for a paper.

        Returns:
            MSA object w/ subselected sequences.
        """
        assert mode in ("max", "min")
        if self.depth <= num_seqs:
            return self

        indices = greedy_select_indices(self.array, num_seqs, mode)
        return self.select_sequences(indices)

    def hhfilter(
        self,
        seqid: int = 90,
        diff: int = 0,
        cov: int = 0,
        qid: int = 0,
        qsc: float = -20.0,
        binary: str = "hhfilter",
    ) -> MSA:
        """Apply hhfilter to the sequences in the MSA and return a filtered MSA."""

        indices = hhfilter(
            self.sequences,
            seqid=seqid,
            diff=diff,
            cov=cov,
            qid=qid,
            qsc=qsc,
            binary=binary,
        )
        return self.select_sequences(indices)

    def select_random_sequences(self, num_seqs: int) -> MSA:
        """Uses random sampling to subselect sequences from the MSA. Always
        keeps the query sequence.
        """
        if num_seqs >= self.depth:
            return self

        # Subselect random, always keeping the query sequence.
        indices = np.sort(
            np.append(
                0, np.random.choice(self.depth - 1, num_seqs - 1, replace=False) + 1
            )
        )
        msa = self.select_sequences(indices)
        return msa

    def select_diverse_sequences(self, num_seqs: int) -> MSA:
        """Applies hhfilter to select ~num_seqs sequences, then uses random sampling
        to subselect if necessary.
        """
        if num_seqs >= self.depth:
            return self

        msa = self.hhfilter(diff=num_seqs)
        if num_seqs < msa.depth:
            msa = msa.select_random_sequences(num_seqs)
        return msa

    def pad_to_depth(self, depth: int) -> MSA:
        if depth < self.depth:
            raise ValueError(f"Cannot pad to depth {depth} when depth is {self.depth}")
        elif depth == self.depth:
            return self

        num_to_add = depth - self.depth
        extra_entries = [FastaEntry("", "-" * self.seqlen) for _ in range(num_to_add)]
        # Padded rows are all-gap, so they contribute zero deletions.
        deletions = self._aligned_deletions()
        if deletions is not None:
            pad = np.zeros((num_to_add, self.seqlen), dtype=deletions.dtype)
            deletions = np.concatenate([deletions, pad], axis=0)
        return dataclasses.replace(
            self, entries=self.entries + extra_entries, deletions=deletions
        )

    @classmethod
    def stack(
        cls, msas: Sequence[MSA], remove_query_from_later_msas: bool = True
    ) -> MSA:
        """Stack a series of MSAs. Optionally remove the query from msas after the first."""
        all_entries = []
        deletion_rows: list[np.ndarray] = []
        for i, msa in enumerate(msas):
            entries = msa.entries
            dels = msa._aligned_deletions()
            if i > 0 and remove_query_from_later_msas:
                entries = entries[1:]
                if dels is not None:
                    dels = dels[1:]
            all_entries.extend(entries)
            if dels is not None:
                deletion_rows.append(dels)
        # Carry deletions only if every input contributed a column-aligned array of
        # matching width
        deletions = None
        if (
            len(deletion_rows) == len(msas)
            and len({d.shape[1] for d in deletion_rows}) == 1
        ):
            deletions = np.concatenate(deletion_rows, axis=0)
        return cls(entries=all_entries, deletions=deletions)

    @cached_property
    def seqid(self) -> np.ndarray:
        array = self.array.view(np.uint8)
        seqid = 1 - cdist(array[0][None], array, "hamming")
        return seqid[0]

    @classmethod
    def concat(
        cls,
        msas: Sequence[MSA],
        join_token: str | None = "|",
        allow_depth_mismatch: bool = False,
    ) -> MSA:
        """Concatenate a series of MSAs horizontally, along the sequence dimension."""
        if not msas:
            raise ValueError("Cannot concatenate an empty list of MSAs")
        msa_depths = [msa.depth for msa in msas]
        if len(set(msa_depths)) != 1:
            if not allow_depth_mismatch:
                raise ValueError("Depth mismatch in concatenating MSAs")
            else:
                max_depth = max(msa_depths)
                msas = [msa.pad_to_depth(max_depth) for msa in msas]
        headers = [
            "|".join([str(h) for h in headers])
            for headers in zip(*(msa.headers for msa in msas))
        ]

        if join_token is None:
            join_token = ""

        seqs = [join_token.join(vals) for vals in zip(*(msa.sequences for msa in msas))]
        entries = [FastaEntry(header, seq) for header, seq in zip(headers, seqs)]
        # A non-empty join token inserts columns with no deletion counterpart, so
        # the column alignment only survives when chains are concatenated directly.
        deletions = None
        if join_token == "":
            per_msa = [msa._aligned_deletions() for msa in msas]
            if all(d is not None for d in per_msa):
                deletions = np.concatenate(per_msa, axis=1)  # ty: ignore[no-matching-overload]
        return cls(entries, deletions=deletions)


@dataclass(frozen=True)
class FastMSA(SequentialDataclass):
    """Object-oriented interface to an MSA stored as a numpy uint8 array."""

    array: np.ndarray
    headers: list[str] | None = None

    def __post_init__(self):
        if self.headers is not None:
            assert len(self.headers) == self.depth, (
                "Number of headers must match depth."
            )

    @classmethod
    def from_bytes(cls, data: bytes) -> FastMSA:
        version_bytes, seqlen_bytes, depth_bytes, data = (
            data[:1],
            data[1:5],
            data[5:9],
            data[9:],
        )
        version = int.from_bytes(version_bytes, "little")
        if version != 1:
            raise ValueError(f"Unsupported version: {version}")
        seqlen = int.from_bytes(seqlen_bytes, "little")
        depth = int.from_bytes(depth_bytes, "little")
        array_bytes, header_bytes = data[: seqlen * depth], data[seqlen * depth :]
        array = np.frombuffer(array_bytes, dtype="|S1")
        array = array.reshape(depth, seqlen)
        headers = header_bytes.decode().split("\n")
        # Sometimes the separation is two newlines, which results in an empty header.
        headers = [header for header in headers if header]
        # If all headers were empty (e.g., saved from from_sequences), use empty headers
        if len(headers) == 0 and depth > 0:
            headers = [""] * depth
        return cls(array, headers)

    @classmethod
    def from_sequence_bytes(cls, data: bytes) -> FastMSA:
        seqlen_bytes, array_bytes = data[:4], data[4:]
        seqlen = int.from_bytes(seqlen_bytes, "little")
        array = np.frombuffer(array_bytes, dtype="|S1")
        array = array.reshape(-1, seqlen)
        return cls(array)

    @property
    def depth(self) -> int:
        return self.array.shape[0]

    @property
    def seqlen(self) -> int:
        return self.array.shape[1]

    def __len__(self):
        return self.seqlen

    def __getitem__(self, indices: int | list[int] | slice | np.ndarray):
        if isinstance(indices, int):
            indices = [indices]

        return dataclasses.replace(self, array=self.array[:, indices])

    def select_sequences(self, indices: Sequence[int] | np.ndarray) -> FastMSA:
        """Subselect rows of the MSA."""
        array = self.array[indices]
        headers = (
            [self.headers[idx] for idx in indices] if self.headers is not None else None
        )
        return dataclasses.replace(self, array=array, headers=headers)

    def select_random_sequences(self, num_seqs: int) -> FastMSA:
        """Uses random sampling to subselect sequences from the MSA. Always
        keeps the query sequence.
        """
        if num_seqs >= self.depth:
            return self

        # Subselect random, always keeping the query sequence.
        indices = np.sort(
            np.append(
                0, np.random.choice(self.depth - 1, num_seqs - 1, replace=False) + 1
            )
        )
        msa = self.select_sequences(indices)
        return msa

    def pad_to_depth(self, depth: int) -> FastMSA:
        if depth < self.depth:
            raise ValueError(f"Cannot pad to depth {depth} when depth is {self.depth}")
        elif depth == self.depth:
            return self

        num_to_add = depth - self.depth
        array = np.pad(
            self.array,
            [(0, num_to_add), (0, 0)],
            constant_values=ord("-") if self.array.dtype == np.uint8 else b"-",
        )
        headers = self.headers
        if headers is not None:
            headers = headers + [""] * num_to_add
        return dataclasses.replace(self, array=array, headers=headers)

    @classmethod
    def concat(
        cls,
        msas: Sequence[FastMSA],
        join_token: str | None = None,
        allow_depth_mismatch: bool = False,
    ) -> FastMSA:
        """Concatenate a series of MSAs horizontally, along the sequence dimension."""
        if not msas:
            raise ValueError("Cannot concatenate an empty list of MSAs")
        if join_token is not None and join_token != "":
            raise NotImplementedError("join_token is not supported for FastMSA")

        msa_depths = [msa.depth for msa in msas]
        if len(set(msa_depths)) != 1:
            if not allow_depth_mismatch:
                raise ValueError("Depth mismatch in concatenating MSAs")
            else:
                max_depth = max(msa_depths)
                msas = [msa.pad_to_depth(max_depth) for msa in msas]
        headers = [
            "|".join([str(h) for h in headers])
            for headers in zip(
                *(
                    msa.headers if msa.headers is not None else [""] * msa.depth
                    for msa in msas
                )
            )
        ]

        array = np.concatenate([msa.array for msa in msas], axis=1)
        return cls(array, headers)

    def to_msa(self) -> MSA:
        headers = (
            self.headers
            if self.headers is not None
            else [f"seq{i}" for i in range(self.depth)]
        )
        entries = [
            FastaEntry(header, b"".join(row).decode())
            for header, row in zip(headers, self.array)
        ]
        return MSA(entries)

    @classmethod
    def stack(
        cls, msas: Sequence[FastMSA], remove_query_from_later_msas: bool = True
    ) -> FastMSA:
        """Stack a series of MSAs. Optionally remove the query from msas after the first."""
        arrays = []
        all_headers = []
        for i, msa in enumerate(msas):
            array = msa.array
            headers = msa.headers
            if i > 0 and remove_query_from_later_msas:
                array = array[1:]
                if headers is not None:
                    headers = headers[1:]
            arrays.append(array)
            if headers is not None:
                all_headers.extend(headers)
        return cls(np.concatenate(arrays, axis=0), all_headers)
