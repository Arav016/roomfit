import io

from PIL import Image

from roomfit.fit import ItemSpec, check_fit
from roomfit.render import render_layout, render_room


def test_render_room_and_layout_are_valid_pngs(bedroom):
    img = Image.open(io.BytesIO(render_room(bedroom)))
    assert img.format == "PNG" and img.width > 400

    for spec in [ItemSpec("Desk", 120, 60, 75, "desk"), ItemSpec("Sofa", 200, 90, 85, "sofa"),
                 ItemSpec("Huge", 500, 100, 80, "sofa")]:
        png = render_layout(bedroom, check_fit(bedroom, spec), spec.name, "$199")
        assert Image.open(io.BytesIO(png)).format == "PNG"
