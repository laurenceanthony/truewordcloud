# TrueWordCloud v1.2.1 Release Notes

## Outline
This release is a focused update to TrueWordCloud following `v1.2.0`. The main functional addition is support for generating transparent-background word clouds, making it easier to place outputs on slides, web pages, and other non-white backgrounds. This release also improves the project documentation by adding visual examples directly to the README.

## Changes

### New Feature: Transparent Background Output
- Added a new `use_transparent_background` parameter to `TrueWordCloud.__init__()`.
- When enabled, generated word clouds are created in `RGBA` mode with a fully transparent background instead of a solid RGB background color.
- Transparent output also applies to fallback images created when no words can be placed.

### Mask Outline Compatibility Improvements
- Updated mask outline rendering so outlines work correctly on both `RGB` and `RGBA` images.
- Output images now preserve the correct image mode after mask outlines are drawn.

### Documentation and Example Updates
- Updated the main `README.md` to include embedded example images for layout methods, masks, and color-mask workflows.
- Added a short explanation of why canvas sizes can differ across layout methods while preserving true proportional sizing.
- Refreshed bundled mask asset images used in the documentation.

## Upgrade Notes
- This release is backward-compatible with `v1.2.0` unless you want to use transparent output.
- To generate a transparent-background image, pass `use_transparent_background=True` when constructing `TrueWordCloud`.
- Existing code that relies on solid backgrounds will continue to work without changes.

## Example

```python
from truewordcloud import TrueWordCloud

values = {"python": 100, "data": 80, "science": 60}

twc = TrueWordCloud(
    values=values,
    method="greedy",
    use_transparent_background=True,
)

image = twc.generate()
image.save("wordcloud_transparent.png")
```

---
For more details, see the README and previous release notes.
