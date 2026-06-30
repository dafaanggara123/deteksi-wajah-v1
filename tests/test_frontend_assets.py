from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
JS = (ROOT / "frontend" / "js" / "app.js").read_text(encoding="utf-8")
CSS = (ROOT / "frontend" / "css" / "styles.css").read_text(encoding="utf-8")


def test_download_controls_exist_and_are_wired():
    for element_id in (
        "downloadPredictionButton",
        "downloadPredictionJsonButton",
        "uploadActionStatus",
    ):
        assert f'id="{element_id}"' in HTML
        assert element_id in JS

    assert 'addEventListener("click", downloadPredictionImage)' in JS
    assert 'addEventListener("click", downloadPredictionJson)' in JS
    assert "setDownloadButtonsEnabled(true)" in JS


def test_export_functions_and_styles_exist():
    assert "function downloadPredictionImage()" in JS
    assert "function downloadPredictionJson()" in JS
    assert "function triggerBlobDownload" in JS
    assert "#downloadPredictionButton" in CSS
    assert "#downloadPredictionJsonButton" in CSS
    assert "pointer-events: none !important" in CSS
