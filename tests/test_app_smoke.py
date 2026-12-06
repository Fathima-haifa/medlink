"""End-to-end smoke tests for the MedLink Streamlit application."""

from streamlit.testing.v1 import AppTest


def _assert_no_indented_html_blocks(at: AppTest) -> None:
    """Verify no HTML markdown element has >=4-space indentation or blank lines."""
    for m in at.markdown:
        val = m.value
        if "<div" in val or "<span" in val or "<style" in val or "<svg" in val or "<table" in val:
            assert m.proto.allow_html is True, f"HTML markdown missing unsafe_allow_html=True: {val[:100]}"
            for line in val.splitlines():
                assert line.strip() != "", f"Blank line found inside HTML block: {val[:120]}"
                leading_spaces = len(line) - len(line.lstrip(" "))
                assert leading_spaces < 4, f"Line indented >=4 spaces inside HTML block: {line!r}"


def test_my_clinic_first_tab_and_find_nearby_flow():
    at = AppTest.from_file("app.py", default_timeout=25)
    at.run()

    assert not at.exception, f"App raised unexpected exception: {at.exception}"
    _assert_no_indented_html_blocks(at)

    # Top facility selector exists with expected label
    fac_sel = [sb for sb in at.selectbox if sb.label == "You are signed in as:"][0]
    assert fac_sel.value == "FAC-A"

    # First navigation tab is "My Clinic"
    nav_radio = [r for r in at.radio if r.label == "Navigate"][0]
    assert nav_radio.options[0] == "My Clinic"
    assert nav_radio.value == "My Clinic"

    all_markdown = "\n".join(m.value for m in at.markdown)
    assert "Action needed" in all_markdown
    assert "Medicine X" in all_markdown
    assert "Stock I can share" in all_markdown

    # Click "Find it nearby" -> navigates to Connected Network Hub -> Find Medicine Nearby
    find_btn = [b for b in at.button if b.label == "Find it nearby"][0]
    find_btn.click().run()
    assert not at.exception
    _assert_no_indented_html_blocks(at)

    nav_radio = [r for r in at.radio if r.label == "Navigate"][0]
    assert nav_radio.value == "Connected Network Hub"
    hub_radio = [r for r in at.radio if r.label == "Hub Section"][0]
    assert hub_radio.value == "Find Medicine Nearby"

    # Send request from FAC-A to FAC-B (Bharati Hospital) and verify confirmation names donor
    req_btn = [b for b in at.button if "Send request to Bharati Hospital" in b.label][0]
    req_btn.click().run()
    assert not at.exception
    success_msgs = " ".join(s.value for s in at.success)
    assert "Bharati Hospital" in success_msgs

    # Switch to FAC-B: Bharati Hospital must NOT appear as a donor in its own "Find Medicine Nearby"
    fac_sel = [sb for sb in at.selectbox if sb.label == "You are signed in as:"][0]
    fac_sel.set_value("FAC-B").run()
    assert not at.exception
    assert not any("Send request to Bharati" in b.label for b in at.button)

    # Switch to "Requests I Received" as FAC-B and verify FAC-A's request is there
    hub_radio = [r for r in at.radio if r.label == "Hub Section"][0]
    hub_radio.set_value("Requests I Received").run()
    assert not at.exception
    _assert_no_indented_html_blocks(at)
    received_md = "\n".join(m.value for m in at.markdown)
    assert "Asha Nagar PHC is asking for" in received_md


def test_overview_guide_story_and_what_if_slider():
    at = AppTest.from_file("app.py", default_timeout=25)
    at.run()

    nav_radio = [r for r in at.radio if r.label == "Navigate"][0]
    nav_radio.set_value("Overview").run()
    assert not at.exception
    _assert_no_indented_html_blocks(at)

    all_markdown = "\n".join(m.value for m in at.markdown)
    assert "How to use this" in all_markdown
    assert "stockouts we can still prevent this week" in all_markdown

    # Click "Show me the story" button in sidebar
    story_btn = [b for b in at.button if "Show me the story" in b.label][0]
    story_btn.click().run()
    assert not at.exception
    _assert_no_indented_html_blocks(at)
    assert "Step 1 of 4" in "\n".join(m.value for m in at.markdown)

    # Trigger demand spike via What-If slider
    spike_slider = [s for s in at.slider if "Patient demand change" in s.label][0]
    spike_slider.set_value(40).run()
    assert not at.exception
    _assert_no_indented_html_blocks(at)
