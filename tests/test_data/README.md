# Test Data Directory Structure

This directory contains test images organized by similarity type for the image_search test suite.

## Directory Structure

```
test_data/
├── identical/     # Images that are identical or near-identical
├── similar/       # Images that are similar but not identical
└── different/     # Images that are completely different
```

## Usage

### Identical Images Directory (`identical/`)
Place pairs or groups of images that are:
- Exact duplicates
- Same image in different formats
- Images with only metadata differences
- Same photo with minor JPEG compression differences

These images should produce:
- **Perceptual Hash**: Distance of 0 or very close to 0
- **SIFT Matching**: 90-100% match score

### Similar Images Directory (`similar/`)
Place images that are:
- Same scene from slightly different angles
- Same subject with different lighting
- Same photo with minor edits (crop, color adjustment)
- Photos of the same print/subject

These images should produce:
- **Perceptual Hash**: Low distance (within threshold)
- **SIFT Matching**: 30-80% match score

### Different Images Directory (`different/`)
Place images that are:
- Completely different scenes
- Different subjects
- Unrelated content

These images should produce:
- **Perceptual Hash**: High distance (above threshold)
- **SIFT Matching**: 0-20% match score

## Adding Test Images

To add your own test images:

1. Choose the appropriate directory based on similarity type
2. Add image files in supported formats (JPG, PNG, BMP, DNG, PEF, NEF)
3. Use descriptive filenames
4. Document any special cases in test code

## Note

The test suite uses the `sample_images` fixture in `conftest.py` which automatically generates test images. This directory is for:
- Manual testing
- Custom test cases
- Real-world image samples
- Edge case testing

You don't need to populate these directories for the automated tests to run successfully.

## Supported Image Formats

- JPEG (.jpg, .jpeg)
- PNG (.png)
- BMP (.bmp)
- RAW formats:
  - DNG (.dng)
  - PEF (.pef)
  - NEF (.nef)
