import numpy as np

from esm.models.esmfold2.paired_msa import msa_to_res_type_and_deletions
from esm.utils.msa.msa import MSA, a3m_deletion_counts
from esm.utils.parsing import FastaEntry


def test_insertion_gaps_do_not_count_as_inserted_residues():
    expected = np.array([0, 1, 0])
    for sequence in ("AcDE", "Ac.DE", "A..c..DE"):
        np.testing.assert_array_equal(a3m_deletion_counts(sequence), expected)


def test_paired_features_ignore_insertion_gaps():
    mapping = {"A": 0, "D": 1, "E": 2}
    for sequence in ("AcDE", "Ac.DE", "A..c..DE"):
        msa = MSA(entries=[FastaEntry("query", sequence)])
        residues, deletions = msa_to_res_type_and_deletions(msa, mapping)
        np.testing.assert_array_equal(residues, [[0, 1, 2]])
        np.testing.assert_array_equal(deletions, [[0, 1, 0]])
