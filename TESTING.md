# pytest Testing Infrastructure for image_search

Complete pytest testing setup for the image_search project with comprehensive test coverage.

## 📁 Directory Structure

```
image_search/
├── pytest.ini                      # Pytest configuration
├── requirements-test.txt           # Testing dependencies
├── tests/
│   ├── __init__.py
│   ├── conftest.py                # Shared fixtures and test configuration
│   ├── test_phash_matcher.py      # Tests for PerceptualHashMatcher
│   ├── test_sift_matcher.py       # Tests for SiftMatcher
│   └── test_data/                 # Test images directory
│       ├── README.md
│       ├── identical/             # Identical test images
│       ├── similar/               # Similar test images
│       └── different/             # Different test images
```

## 🚀 Quick Start

### 1. Install Testing Dependencies

```bash
pip install -r requirements-test.txt
```

Or install individually:
```bash
pip install pytest>=8.0.0 pytest-cov>=4.1.0
```

### 2. Run All Tests

```bash
pytest
```

### 3. Run Tests with Coverage

```bash
pytest --cov=. --cov-report=html
```

View coverage report by opening `htmlcov/index.html` in your browser.

## 🧪 Running Specific Tests

### Run only unit tests
```bash
pytest -m unit
```

### Run only integration tests
```bash
pytest -m integration
```

### Run tests for a specific module
```bash
pytest tests/test_phash_matcher.py
pytest tests/test_sift_matcher.py
```

### Run a specific test class
```bash
pytest tests/test_phash_matcher.py::TestComputeHash
```

### Run a specific test function
```bash
pytest tests/test_phash_matcher.py::TestComputeHash::test_compute_hash_valid_image
```

### Run tests matching a pattern
```bash
pytest -k "hash"           # Run all tests with "hash" in name
pytest -k "cache"          # Run all tests with "cache" in name
pytest -k "not slow"       # Skip slow tests
```

### Run with verbose output
```bash
pytest -v                  # Verbose
pytest -vv                 # Extra verbose
```

## 📊 Test Markers

Tests are organized with the following markers:

- **`@pytest.mark.unit`**: Fast, isolated unit tests
- **`@pytest.mark.integration`**: Integration tests using multiple components
- **`@pytest.mark.slow`**: Slow-running tests (batch processing, etc.)
- **`@pytest.mark.parametrize`**: Parametrized tests with multiple inputs

### Examples:
```bash
pytest -m "unit"                    # Only unit tests
pytest -m "integration"             # Only integration tests
pytest -m "not slow"                # Skip slow tests
pytest -m "unit and not slow"       # Fast unit tests only
```

## 📋 Test Coverage

### test_phash_matcher.py
Comprehensive tests for `PerceptualHashMatcher`:
- ✅ Initialization with default and custom parameters
- ✅ RAW file extension handling (.dng, .pef, .nef)
- ✅ Image loading (regular and corrupted files)
- ✅ Hash computation and comparison
- ✅ Cache save/load functionality
- ✅ Match score calculation
- ✅ Batch processing
- ✅ Integration workflows

**Test Classes:**
- `TestPerceptualHashMatcherInit`
- `TestRawExtensions`
- `TestLoadImage`
- `TestComputeHash`
- `TestSaveLoadHash`
- `TestCompareHashes`
- `TestCalculateMatchScore`
- `TestIsMatch`
- `TestProcessImage`
- `TestBatchProcess`
- `TestIntegration`

### test_sift_matcher.py
Comprehensive tests for `SiftMatcher`:
- ✅ Initialization with various SIFT parameters
- ✅ Feature extraction from images
- ✅ Feature save/load to cache
- ✅ Image resizing for large images
- ✅ Feature matching between images
- ✅ Match score calculation
- ✅ Visualization generation
- ✅ Integration workflows

**Test Classes:**
- `TestSiftMatcherInit`
- `TestExtractFeatures`
- `TestSaveLoadFeatures`
- `TestResizeImage`
- `TestMatchFeatures`
- `TestCalculateMatchScore`
- `TestProcessImage`
- `TestVisualizeMatches`
- `TestIntegration`

## 🛠️ Fixtures Available

The following fixtures are available in `conftest.py`:

### Session-scoped Fixtures
- **`test_data_dir`**: Path to test_data directory
- **`sample_images`**: Dict of generated test images (identical, similar, different)

### Function-scoped Fixtures
- **`phash_matcher`**: Default PerceptualHashMatcher instance
- **`phash_matcher_custom`**: Custom PerceptualHashMatcher (hash_size=32)
- **`sift_matcher`**: Default SiftMatcher instance
- **`sift_matcher_custom`**: Custom SiftMatcher (nfeatures=1000)
- **`temp_image`**: Function to create temporary test images
- **`temp_pil_image`**: Function to create temporary PIL images
- **`temp_dir_with_images`**: Temporary directory with multiple images
- **`cache_dir`**: Temporary cache directory

### Example Usage:
```python
def test_my_feature(phash_matcher, temp_image):
    img_path = temp_image(200, 200, (100, 150, 200))
    hash_obj = phash_matcher.compute_hash(img_path)
    assert hash_obj is not None
```

## 📈 Coverage Reports

### Generate Coverage Reports

**Terminal Report:**
```bash
pytest --cov=. --cov-report=term-missing
```

**HTML Report:**
```bash
pytest --cov=. --cov-report=html
```
Then open `htmlcov/index.html`

**XML Report (for CI/CD):**
```bash
pytest --cov=. --cov-report=xml
```

## ⚙️ Configuration

### pytest.ini
The `pytest.ini` file configures:
- Test discovery patterns
- Coverage settings (omits tests/, __pycache__, venv/)
- Test markers
- Output formatting
- Logging options

### requirements-test.txt
Testing dependencies:
- `pytest>=8.0.0` - Testing framework
- `pytest-cov>=4.1.0` - Coverage plugin

## 🎯 Best Practices

1. **Run tests before committing:**
   ```bash
   pytest -m "not slow"
   ```

2. **Check coverage regularly:**
   ```bash
   pytest --cov=. --cov-report=term-missing
   ```

3. **Add new tests for new features:**
   - Unit tests in appropriate test file
   - Use existing fixtures
   - Add integration tests for workflows

4. **Use markers appropriately:**
   ```python
   @pytest.mark.unit
   @pytest.mark.parametrize("param", [val1, val2])
   def test_something(param):
       ...
   ```

## 🐛 Debugging Tests

### Run with debugging output
```bash
pytest -vv --tb=long
pytest -vv --pdb          # Drop into debugger on failure
pytest -vv --lf           # Run last failed tests
pytest -vv --ff           # Run failed tests first
```

### Print statements
```bash
pytest -s                 # Show print statements
pytest -s -vv            # Verbose with print statements
```

## 🔄 Continuous Integration

For CI/CD pipelines, use:
```bash
pytest --cov=. --cov-report=xml --junitxml=junit.xml -m "not slow"
```

This generates:
- `coverage.xml` - Coverage report for tools like Codecov
- `junit.xml` - Test results in JUnit format

## 📝 Adding New Tests

1. Create test file in `tests/` directory
2. Import necessary fixtures from `conftest.py`
3. Organize tests into classes
4. Use appropriate markers
5. Add parametrized tests for multiple scenarios

Example:
```python
import pytest
from my_module import MyClass

class TestMyClass:
    @pytest.mark.unit
    def test_initialization(self):
        obj = MyClass()
        assert obj is not None
    
    @pytest.mark.unit
    @pytest.mark.parametrize("value,expected", [
        (1, 2),
        (2, 4),
        (3, 6),
    ])
    def test_double(self, value, expected):
        obj = MyClass()
        assert obj.double(value) == expected
```

## 🎓 Learning Resources

- [pytest documentation](https://docs.pytest.org/)
- [pytest-cov documentation](https://pytest-cov.readthedocs.io/)
- [Effective Python Testing With Pytest](https://realpython.com/pytest-python-testing/)

## 📞 Support

For issues or questions about the test suite:
1. Check test output for error messages
2. Review fixture definitions in `conftest.py`
3. Ensure all dependencies are installed
4. Check that test images are accessible

---

**Happy Testing! 🧪✨**
