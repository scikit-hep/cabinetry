import copy
from unittest import mock

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

from cabinetry.visualize import plot_model


def test_data_mc(tmp_path, utils, caplog):
    fname = tmp_path / "fig.png"
    histo_dict_list = [
        {
            "label": "Background",
            "isData": False,
            "yields": np.asarray([12.5, 14]),
            "variable": "x",
        },
        {
            "label": "Signal",
            "isData": False,
            "yields": np.asarray([2, 5]),
            "variable": "x",
        },
        {
            "label": "Data",
            "isData": True,
            "yields": np.asarray([13, 15]),
            "variable": "x",
        },
    ]
    total_model_unc = np.sqrt([0.17, 0.29])
    bin_edges = np.asarray([1, 2, 3])

    fig = plot_model.data_mc(
        histo_dict_list,
        total_model_unc,
        bin_edges,
        figure_path=fname,
        label="Signal region\npre-fit",
    )
    utils.assert_images_match("tests/visualize/reference/data_mc.png", fname)

    # compare figure returned by function
    fname = tmp_path / "fig_from_return.png"
    fig.savefig(fname)
    utils.assert_images_match("tests/visualize/reference/data_mc.png", fname)

    histo_dict_list_log = copy.deepcopy(histo_dict_list)
    histo_dict_list_log[0]["yields"] = np.asarray([2000, 14])
    histo_dict_list_log[2]["yields"] = np.asarray([2010, 15])
    total_model_unc_log = np.asarray([50, 1.5])
    bin_edges_log = np.asarray([10, 100, 1000])
    fname_log = fname.with_name(fname.stem + "_log" + fname.suffix)

    # automatic log scale
    plot_model.data_mc(
        histo_dict_list_log,
        total_model_unc_log,
        bin_edges_log,
        figure_path=fname,
        log_scale_x=True,
        label="Signal region\npre-fit",
    )
    utils.assert_images_match("tests/visualize/reference/data_mc_log.png", fname_log)

    # linear scale forced
    plot_model.data_mc(
        histo_dict_list,
        total_model_unc,
        bin_edges,
        figure_path=fname,
        log_scale=False,
        label="Signal region\npre-fit",
    )
    utils.assert_images_match("tests/visualize/reference/data_mc.png", fname)

    # log scale forced
    plot_model.data_mc(
        histo_dict_list_log,
        total_model_unc_log,
        bin_edges_log,
        figure_path=fname,
        log_scale=True,
        log_scale_x=True,
        label="Signal region\npre-fit",
    )
    utils.assert_images_match("tests/visualize/reference/data_mc_log.png", fname_log)

    # do not save figure, but close it
    # one bin with zero model prediction
    # custom histogram colors
    histo_dict_list[0]["yields"] = np.asarray([0, 14])
    histo_dict_list[1]["yields"] = np.asarray([0, 5])
    caplog.clear()
    with mock.patch("cabinetry.visualize.utils._save_and_close") as mock_close_safe:
        with pytest.warns() as warn_record:
            fig = plot_model.data_mc(
                histo_dict_list,
                total_model_unc_log,
                bin_edges_log,
                label="",
                colors={"Background": "blue", "Signal": "red"},
                close_figure=True,
            )
            assert mock_close_safe.call_args_list == [((fig, None, True), {})]
            # custom colors propagated to histogram
            assert fig.axes[0].patches[0].get_facecolor() == mpl.colors.to_rgba("blue")
            assert fig.axes[0].patches[1].get_facecolor() == mpl.colors.to_rgba("red")

    assert "predicted yield is zero in 1 bin(s), excluded from ratio plot" in [
        rec.message for rec in caplog.records
    ]
    caplog.clear()

    # expect three RuntimeWarnings from numpy due to division by zero
    assert sum("divide by zero" in str(m.message) for m in warn_record) == 3

    # negative bin yield
    histo_dict_list[0]["yields"] = [-50, -50]
    with pytest.raises(
        ValueError, match=r"abc total model yield has negative bin\(s\): \[-50, -45\]"
    ):
        plot_model.data_mc(
            histo_dict_list, total_model_unc_log, bin_edges_log, label="abc"
        )

    plt.close("all")


def test_data_mc_histogram_artists():
    bin_edges = np.asarray([1, 2, 4, 8])
    histogram_dict_list = [
        {
            "label": label,
            "isData": label == "Data",
            "yields": np.asarray(yields),
            "variable": "x",
        }
        for label, yields in (
            ("Background", [4, 0, 8]),
            ("Signal", [2, 0, -1]),
            ("Data", [6, 2, 7]),
        )
    ]

    with np.errstate(divide="ignore", invalid="ignore"):
        figure = plot_model.data_mc(
            histogram_dict_list,
            np.asarray([0.6, 0.5, 1.4]),
            bin_edges,
            close_figure=True,
        )
    main_ax, ratio_ax = figure.axes
    background, signal, uncertainty = main_ax.patches
    (ratio_band,) = ratio_ax.patches

    for artist in (background, signal, uncertainty, ratio_band):
        assert isinstance(artist, mpl.patches.StepPatch)
        np.testing.assert_array_equal(artist.get_data().edges, bin_edges)

    np.testing.assert_array_equal(background.get_data().values, [4, 0, 8])
    np.testing.assert_array_equal(background.get_data().baseline, [0, 0, 0])
    np.testing.assert_array_equal(signal.get_data().values, [6, 0, 7])
    np.testing.assert_array_equal(signal.get_data().baseline, [4, 0, 8])
    assert background.get_facecolor() == mpl.colors.to_rgba("C0")
    assert signal.get_facecolor() == mpl.colors.to_rgba("C1")
    assert uncertainty.get_hatch() == ratio_band.get_hatch() == "///"
    np.testing.assert_allclose(uncertainty.get_data().values, [6.6, 0.5, 8.4])
    np.testing.assert_allclose(uncertainty.get_data().baseline, [5.4, -0.5, 5.6])
    np.testing.assert_allclose(ratio_band.get_data().values, [1.1, np.nan, 1.2])
    np.testing.assert_allclose(ratio_band.get_data().baseline, [0.9, np.nan, 0.8])
    assert sum(ratio_band.get_path().codes == mpl.path.Path.MOVETO) == 2
    assert [text.get_text() for text in main_ax.get_legend().texts] == [
        "Signal",
        "Background",
        "Uncertainty",
        "Data",
    ]


def test_templates(tmp_path, utils, caplog):
    fname = tmp_path / "fig.png"
    nominal_histo = {
        "yields": np.asarray([1.0, 1.2]),
        "stdev": np.asarray([0.05, 0.06]),
    }
    up_histo_orig = {
        "yields": np.asarray([1.2, 1.7]),
        "stdev": np.asarray([0.05, 0.07]),
    }
    down_histo_orig = {
        "yields": np.asarray([0.9, 0.9]),
        "stdev": np.asarray([0.06, 0.07]),
    }
    up_histo_mod = {"yields": np.asarray([1.3, 1.6]), "stdev": np.asarray([0.05, 0.07])}
    down_histo_mod = {
        "yields": np.asarray([0.85, 0.95]),
        "stdev": np.asarray([0.06, 0.07]),
    }
    bin_edges = np.asarray([0.0, 1.0, 2.0])
    variable = "x"
    label = "region: Signal region\nsample: Signal\nsystematic: Modeling"

    fig = plot_model.templates(
        nominal_histo,
        up_histo_orig,
        down_histo_orig,
        up_histo_mod,
        down_histo_mod,
        bin_edges,
        variable,
        figure_path=fname,
        label=label,
    )
    utils.assert_images_match("tests/visualize/reference/templates.png", fname)

    (nominal_band,) = fig.axes[0].patches
    (ratio_band,) = fig.axes[1].patches
    for band in (nominal_band, ratio_band):
        assert isinstance(band, mpl.patches.StepPatch)
        np.testing.assert_array_equal(band.get_data().edges, bin_edges)
    np.testing.assert_allclose(nominal_band.get_data().values, [1.05, 1.26])
    np.testing.assert_allclose(nominal_band.get_data().baseline, [0.95, 1.14])
    np.testing.assert_allclose(ratio_band.get_data().values, [1.05, 1.05])
    np.testing.assert_allclose(ratio_band.get_data().baseline, [0.95, 0.95])

    # compare figure returned by function
    fname = tmp_path / "fig_from_return.png"
    fig.savefig(fname)
    utils.assert_images_match("tests/visualize/reference/templates.png", fname)
    caplog.clear()

    # do not save figure, but close it
    # only single variation specified
    # negative bin present in nominal histogram
    nominal_histo["yields"][0] = -1
    with mock.patch("cabinetry.visualize.utils._save_and_close") as mock_close_safe:
        fig = plot_model.templates(
            nominal_histo,
            up_histo_orig,
            {},
            up_histo_mod,
            {},
            bin_edges,
            variable,
            label=label,
            close_figure=True,
        )
        assert mock_close_safe.call_args_list == [((fig, None, True), {})]
    assert (
        "region: Signal region\nsample: Signal\nsystematic: Modeling nominal histogram "
        "yield has negative bin(s): [-1.0, 1.2], taking absolute value for ratio plot "
        "uncertainty"
    ) in [rec.message for rec in caplog.records]
    caplog.clear()

    plt.close("all")


def test_modifier_grid(tmp_path, utils):
    fname = tmp_path / "fig.png"
    grid_list = [
        np.asarray([[5, 4, 8, 2, 1, 3, 8], [7, 4, 8, 8, 8, 3, 0]]),
        np.asarray([[5, 8, 4, 2, 1, 3, 8], [6, 8, 4, 8, 8, 3, 0]]),
    ]
    axis_labels = [
        ["SR", "CR"],
        ["Background", "Signal"],
        ["a", "b", "c", "d", "e", "f", "mu"],
    ]
    category_map = {
        0: "normfactor",
        1: "shapefactor",
        2: "shapesys",
        3: "lumi",
        4: "staterror",
        5: "normsys + histosys",
        6: "histosys",
        7: "normsys",
        8: "none",
    }

    fig = plot_model.modifier_grid(
        grid_list, axis_labels, category_map, figure_path=fname
    )
    # non-zero tolerance as layout changes very slightly in CI
    utils.assert_images_match("tests/visualize/reference/modifier_grid.png", fname, 16)

    # saving the return figure again seems to slightly change formatting, so instead of
    # doing that here in the test (like in the tests above), do not save the figure
    # automatically and only manually save it in the next test to compare

    # do not save figure, but close it and save returned figure manually
    with mock.patch("cabinetry.visualize.utils._save_and_close") as mock_close_safe:
        fig = plot_model.modifier_grid(
            grid_list, axis_labels, category_map, close_figure=True
        )
        assert mock_close_safe.call_args_list == [((fig, None, True), {})]

    fname = tmp_path / "fig_from_return.png"
    fig.savefig(fname)
    utils.assert_images_match("tests/visualize/reference/modifier_grid.png", fname, 16)

    plt.close("all")
