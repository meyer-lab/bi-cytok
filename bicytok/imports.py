"""File for importing and sampling CITE-seq data."""

from pathlib import Path

import numpy as np
import pandas as pd

path_here = Path(__file__).parent.parent

# Doublets to be dropped, identified by Hao et al.
DOUBLET_ANNOTATION = "CellType2"
DOUBLET_LABEL = "Doublet"

# Isotype control antibodies to be dropped
ISOTYPE_CONTROLS = ["Rag-IgG2c", "Rat-IgG1-1", "Rat-IgG1-2", "Rat-IgG2b"]


def importCITE(annotation: str = "CellType2"):
    """
    Loads CITE-seq surface marker counts and the matching cell type annotations. Drops technical doublets and isotype control markers. See data/README.md for details on the source and meaning of the data.

    Args:
        annotation: name of the cell type annotation column to return. One of
            "CellType1", "CellType2", "CellType3" (weighted nearest neighbor
            annotations) or "CellType1_RNA", "CellType2_RNA" (transcript-based
            annotations).
    Returns:
        CITEmarkerDF: DataFrame of surface marker counts with receptors as columns.
        cell_types: Series of cell type labels named "Cell Type", aligned by row
            position to CITEmarkerDF.
    """
    CITEmarkerDF = pd.read_parquet(path_here / "data" / "CITEdata_SurfMarkers.parquet")
    annotDF = pd.read_parquet(path_here / "data" / "CITE_cell_type_annotations.parquet")

    assert annotation in annotDF.columns, (
        f"Annotation '{annotation}' not found; "
        f"available annotations: {list(annotDF.columns)}"
    )

    CITEmarkerDF = CITEmarkerDF.drop(columns=["Cell", *ISOTYPE_CONTROLS])

    retained = np.flatnonzero((annotDF[DOUBLET_ANNOTATION] != DOUBLET_LABEL).to_numpy())
    CITEmarkerDF = CITEmarkerDF.iloc[retained].reset_index(drop=True)
    annotDF = annotDF.iloc[retained].reset_index(drop=True)

    cell_types = annotDF[annotation].rename("Cell Type")
    return CITEmarkerDF, cell_types


def importRNACITE():
    """
    Loads mRNA counts of surface markers.
    See data/README.md for details on the source and meaning of the data.
    """
    RNAsurfDF = pd.read_parquet(path_here / "data" / "RNAseqSurface.parquet")
    return RNAsurfDF


def import_cell_densities(tissue: str = None) -> pd.DataFrame:
    """
    Loads literature-validated cell type densities from Sender_cell_type_densities.csv.
    See data/README.md for details on the source and meaning of the data.

    Args:
        tissue: if provided, return only rows for this tissue (e.g. "Blood"). If
            None, all tissues are returned.
    Returns:
        density_df: DataFrame of cell type densities. Key columns are "tissue",
            "cell_type", and "density".
    """
    density_df = pd.read_csv(
        path_here / "data" / "Sender_cell_type_densities.csv",
        index_col=0,
        encoding="utf-8-sig",
    )

    if tissue is not None:
        assert tissue in density_df["tissue"].unique(), (
            f"Tissue '{tissue}' not found; "
            f"available tissues: {sorted(density_df['tissue'].unique())}"
        )
        density_df = density_df[density_df["tissue"] == tissue].reset_index(drop=True)

    return density_df


def import_annotation_markers() -> dict[str, set[str]]:
    """
    Loads surface markers used to define cell types by Hao et al. during WNN.
    See data/README.md for details on the source and meaning of the data.
    Returns:
        cell_type_markers: dictionary mapping cell type names to sets of defining
            surface markers.
    """
    markers_df = pd.read_csv(
        path_here / "data" / "Hao_annotation_surface_markers.csv", encoding="utf-8-sig"
    )

    cell_type_markers: dict[str, set[str]] = {}
    for _, row in markers_df.iterrows():
        for col in ["cell_type_main_1", "cell_type_main_2"]:
            ct = str(row[col]).strip()
            if ct and ct != "nan":
                cell_type_markers.setdefault(ct, set()).add(row["surface_marker"])

    return cell_type_markers


def sample_prototype_signal_receptor(
    n_cells: int,
    loc: float = 50,
    scale: float = 5,
    rand_state: int = 42,
) -> np.ndarray:
    """
    Generates a prototypical signal receptor abundance distribution by sampling
    from a normal distribution and clipping negative values to zero.

    Args:
        n_cells: number of cells (values) to generate.
        loc: mean of the normal distribution.
        scale: standard deviation of the normal distribution.
        rand_state: random seed for reproducibility.
    Returns:
        prototype_signal_receptor: array of non-negative prototype signal
            receptor abundance values, one per cell.
    """
    rng = np.random.default_rng(rand_state)
    prototype_signal_receptor = rng.normal(loc=loc, scale=scale, size=(n_cells,))
    prototype_signal_receptor = np.clip(prototype_signal_receptor, a_min=0, a_max=None)
    return prototype_signal_receptor


def sample_receptor_abundances(
    CITE_DF: pd.DataFrame,
    numCells: int,
    targCellType: str,
    offTargCellTypes: list[str] = None,
    rand_state: int = 42,
    rand_state_prototype: int = 42,
    balance: bool = False,
    insert_mock_signal_rec: bool = False,
    silent: bool = True,
    off_targ_proportions: list[float] = None,
) -> pd.DataFrame:
    """
    Samples a subset of cells and converts unprocessed CITE-seq receptor values
        into abundance values. Samples an equal number of target and off target cells.
    Args:
        CITE_DF: dataframe of unprocessed CITE-seq receptor counts
            of different receptors/epitopes (columns) on single cells (row).
            Epitopes are filtered outside of this function.
            The final column should be the cell types of each cell.
        numCells: number of cells to sample
        targCellType: the cell type that will be used to split target and
            off target sampling
        offTargCellTypes: list of cell types that are distinct from target cells.
            If None, all cell types except targCellType will be used.
        rand_state: random seed for sampling cells from the CITE-seq data
        rand_state_prototype: random seed for generating a prototypical signal receptor
        balance: if True, forces sampling of an equal number of target and off-target
            cells
        insert_mock_signal_rec: if True, inserts a prototypical signal receptor with
            a normally distributed count distribution
        silent: if True, suppresses print statements about off-target sampling
        off_targ_proportions: list of floats specifying the proportion of each
            off-target cell type to sample. If None, all off-target cell types will
            be sampled equally.
    Return:
        sampleDF: dataframe containing single cell abundances of
            receptors (column) for each individual cell (row).
            The final column is the cell type of each cell.
    """

    assert numCells <= CITE_DF.shape[0]
    assert "Cell Type" in CITE_DF.columns
    if off_targ_proportions is not None:
        assert offTargCellTypes is not None
        assert len(offTargCellTypes) == len(off_targ_proportions)
    if offTargCellTypes is not None:
        assert targCellType not in offTargCellTypes

    # Sample an equal number of target and off-target cells
    target_cells = CITE_DF[CITE_DF["Cell Type"] == targCellType]
    if offTargCellTypes is not None:
        off_target_cells = CITE_DF[CITE_DF["Cell Type"].isin(offTargCellTypes)]
    else:
        off_target_cells = CITE_DF[CITE_DF["Cell Type"] != targCellType]

    # Split sample size between target and off-target cells. If insufficient target
    #   cells, fill the rest with off-target cells
    num_target_cells = min(numCells // 2, target_cells.shape[0])
    num_off_target_cells = min(numCells - num_target_cells, off_target_cells.shape[0])

    if balance:
        balanced_cell_count = min(num_target_cells, num_off_target_cells)
        num_target_cells = balanced_cell_count
        num_off_target_cells = balanced_cell_count

    sampled_target_cells = target_cells.sample(
        num_target_cells, random_state=rand_state
    )
    if off_targ_proportions is None:
        sampled_off_target_cells = off_target_cells.sample(
            num_off_target_cells, random_state=rand_state
        )
    else:
        for otct in off_target_cells["Cell Type"].unique():
            otct_cells = off_target_cells[off_target_cells["Cell Type"] == otct]
            sampled_otcs = otct_cells.sample(
                min(
                    otct_cells.shape[0],
                    int(
                        num_off_target_cells
                        * off_targ_proportions[offTargCellTypes.index(otct)]
                    ),
                ),
                random_state=rand_state,
            )
            sampled_off_target_cells = (
                pd.concat([sampled_off_target_cells, sampled_otcs])
                if "sampled_off_target_cells" in locals()
                else sampled_otcs
            )

    if not silent:
        print(
            f"Sampled {num_target_cells} target cells and {num_off_target_cells} off-target cells "
            f"(balance={balance})"
        )
        print(
            f"Target cell types: {sampled_target_cells['Cell Type'].value_counts().to_dict()}"
        )
        print(
            f"Off-target cell types: {sampled_off_target_cells['Cell Type'].value_counts().to_dict()}"
        )

    sampleDF = pd.concat([sampled_target_cells, sampled_off_target_cells])

    if insert_mock_signal_rec:
        mock_signal_rec = sample_prototype_signal_receptor(
            sampleDF.shape[0], rand_state=rand_state_prototype
        )
        sampleDF.insert(0, column="sim_signal", value=mock_signal_rec)

    return sampleDF


def filter_receptor_abundances(
    abundance_df: pd.DataFrame,
    targ_cell_type: str | None = None,
    min_mean_abundance: float | None = 5.0,
    off_targ_ratio_threshold: float | None = 1.0,
    whitelist: list[str] | None = None,
    blacklist: list[str] | None = None,
) -> pd.DataFrame:
    """
    Filters receptor abundances by removing biologically irrelevant receptors.
        Biologically relevant receptors are defined as those with sufficient mean
        abundance (can't target a receptor with low overall expression) and those
        that have higher mean expression in target than off-target cells. Whitelisted
        receptors are always included and blacklisted receptors are always excluded.
        Preserves input column order.

        Intended to be applied immediately after importing raw ADT counts (before
        subsampling or expression matching).
    Args:
        abundance_df: DataFrame containing raw receptor abundances and a
            "Cell Type" column.
        targ_cell_type: Cell type used for the off-target:target ratio filter.
            Required when `off_targ_ratio_threshold` is not None.
        min_mean_abundance: Minimum mean abundance threshold (`mean >= threshold`).
            If None, the mean abundance filter is skipped.
        off_targ_ratio_threshold: Maximum allowed `mean_off_targ / mean_targ`
            ratio (`ratio < threshold`). Defaults to 1.0 (strict `mean_targ >
            mean_off_targ`). If None, the ratio filter is skipped.
        whitelist: List of receptors to include regardless of filtering criteria.
        blacklist: List of receptors to exclude regardless of filtering criteria.
    Return:
        A DataFrame containing filtered receptor abundances and the "Cell Type"
        column, preserving the original receptor column order.
    """

    assert "Cell Type" in abundance_df.columns, "Missing cell type annotations"

    whitelist = whitelist or []
    blacklist = blacklist or []
    assert not [r for r in whitelist if r not in abundance_df.columns], (
        "Whitelist receptors not found in data"
    )
    assert not set(whitelist).intersection(set(blacklist)), (
        "Overlap between whitelisted and blacklisted receptors"
    )

    # Separate cell type column for filtering
    cell_type_df = abundance_df["Cell Type"]
    abundance_df = abundance_df.drop(columns=["Cell Type"])

    # Remove blacklisted receptors
    abundance_df = abundance_df.drop(columns=blacklist, errors="ignore")

    passing = set(abundance_df.columns)

    # Filter lowly expressed receptors based on overall mean abundance
    if min_mean_abundance is not None:
        mean_abundances = abundance_df.mean(axis=0)
        passing &= set(mean_abundances[mean_abundances >= min_mean_abundance].index)

    # Filter based on off-target:target mean expression ratio
    if off_targ_ratio_threshold is not None:
        assert targ_cell_type is not None, (
            "targ_cell_type must be provided when off_targ_ratio_threshold is not None"
        )
        assert targ_cell_type in cell_type_df.values, (
            f"Target cell type '{targ_cell_type}' not found in data"
        )
        targ_mask = cell_type_df == targ_cell_type
        mean_targ_abundances = abundance_df[targ_mask].mean(axis=0)
        mean_off_targ_abundances = abundance_df[~targ_mask].mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            off_targ_ratio = np.where(
                mean_targ_abundances > 0,
                mean_off_targ_abundances / mean_targ_abundances,
                np.inf,
            )
        passing &= set(abundance_df.columns[off_targ_ratio < off_targ_ratio_threshold])

    # Apply filtering (receptors must pass all active filters or be whitelisted),
    # preserving original column order.
    relevant_set = passing.union(whitelist)
    relevant_receptors = [col for col in abundance_df.columns if col in relevant_set]
    abundance_df = abundance_df[relevant_receptors]

    # Re-add the cell type column
    abundance_df = pd.concat([abundance_df, cell_type_df], axis=1)

    return abundance_df


def match_receptor_abundances(
    rec_abundances: np.ndarray,
    method: str | None,
    target: float,
) -> np.ndarray:
    """
    Scales each receptor's abundances (columns) to match a common reference level,
        removing per-receptor multiplicative scale differences.
    Args:
        rec_abundances: receptor abundances (rows: cells, columns: receptors)
        method: divisor statistic used for matching. One of "mean", "non-zero mean",
            or None (no matching; rec_abundances is returned unchanged)
        target: reference abundance level that each receptor is scaled to match
    Return:
        matched receptor abundances, same shape as rec_abundances
    """

    if method is None:
        return rec_abundances

    matched = np.array(rec_abundances, dtype=float, copy=True)
    for i in range(matched.shape[1]):
        rec_col = matched[:, i]
        if method == "mean":
            divisor = rec_col.mean()
        elif method == "non-zero mean":
            divisor = rec_col[rec_col != 0].mean()
        else:
            raise ValueError(f"Invalid expr_match method: {method}")
        matched[:, i] = rec_col * target / divisor

    return matched


def sample_test_data(n_obs=100, n_var=10):
    """
    Creates synthetic receptor abundance data for binding model and distribution metric
       unit testing.

    Args:
        n_obs: number of observations (cells)
        n_var: number of variables (receptors)
    Returns:
        recAbundances: synthetic receptor abundance data
        targ: boolean array indicating target cells
        offTarg: boolean array indicating off-target cells
    """
    rng = np.random.default_rng(42)
    recAbundances = rng.normal(loc=50, scale=2, size=(n_obs, n_var))
    targ_ind = rng.choice(n_obs, size=n_obs // 2, replace=False)
    targ = np.zeros(n_obs, dtype=bool)
    targ[targ_ind] = True
    offTarg = ~targ

    # Scale target receptor abundances to higher mean
    recAbundances[targ] = recAbundances[targ] + rng.random() * 5.5 + 0.5

    return recAbundances, targ, offTarg
