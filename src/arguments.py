"""The command line of pipeline-py entrypoints, parsed with obkit.cli."""

from obkit import cli

OUTPUTS = (
    "methods_clusters",
    "methods_pca",
    "methods_hvgs",
    "methods_clustering_info",
    "methods_events",
)


def parse():
    return (
        cli.inputs("data_h5ad", "data_clusters_truth_num")
        .params(
            d_cluster=int,  # target clusters = true clusters + d_cluster
            n_comp=int,  # number of PCs
            n_neig=int,  # number of neighbours (kNN)
            n_hvg=int,  # number of highly variable genes
            # manual: the dataset's suggested QC thresholds
            filter=cli.param(str, choices=["manual"]),
        )
        .outputs(*OUTPUTS)
        .parse()
    )
