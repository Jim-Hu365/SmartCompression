# Contributing to SmartCompression

Thank you for considering contributing to SmartCompression! This document provides guidelines for contributing to the project.

## How to Contribute

### Reporting Bugs

If you find a bug, please open an issue on GitHub with:
- A clear, descriptive title
- Steps to reproduce the issue
- Expected behavior vs actual behavior
- Your environment (OS, Python version, PyTorch version)
- Relevant code snippets or error messages

### Suggesting Enhancements

To suggest new features or improvements:
1. Check if the feature has already been requested
2. Open an issue with a clear description of the enhancement
3. Explain why this feature would be useful
4. Provide examples of how it would work

### Pull Requests

1. **Fork the repository** and create your branch from `main`
2. **Make your changes**:
   - Follow the existing code style
   - Add comments for complex logic
   - Update documentation if needed
3. **Test your changes**:
   - Ensure all existing tests pass
   - Add new tests for new features
4. **Commit your changes**:
   - Use clear, descriptive commit messages
   - Reference relevant issues
5. **Submit a pull request**:
   - Describe what changes you made and why
   - Link to any related issues

## Code Style

- Follow PEP 8 guidelines for Python code
- Use meaningful variable and function names
- Add docstrings to functions and classes
- Keep functions focused and concise
- Use type hints where appropriate

## Project Structure

```
SmartCompression/
├── src/SC/
│   ├── common/          # Core modules (models, data, training, etc.)
│   ├── train.py         # Training script
│   ├── compress.py      # Compression script
│   └── evaluate.py      # Evaluation script
├── data/                # Datasets (auto-downloaded)
├── requirements.txt     # Dependencies
└── README.md
```

## Adding New Features

### Adding a New Model

1. Add model architecture to `src/SC/common/models.py`
2. Update `get_model()` function to support the new model
3. Test training with both CIFAR-10 and CIFAR-100
4. Update documentation

### Adding a New Compression Method

1. Add implementation to `src/SC/common/compression.py`
2. Update `compress_model()` function
3. Test with existing models
4. Update documentation and examples

### Adding a New Dataset

1. Add data loader to `src/SC/common/data_loader.py`
2. Update command-line arguments in train scripts
3. Test with existing models
4. Update documentation

## Testing

Before submitting a pull request:

```bash
# Test training
python train.py --model mobilenetv2 --dataset cifar10 --epochs 1

# Test compression
python compress.py --model mobilenetv2 --dataset cifar10 \
    --model-path [path] --method quantization

# Test evaluation
python evaluate.py --model mobilenetv2 --dataset cifar10 \
    --original-model [path] --compressed-dir [path]
```

## Documentation

- Update README.md for user-facing changes
- Add inline comments for complex code
- Update docstrings for modified functions
- Include usage examples for new features

## Questions?

If you have questions about contributing, feel free to:
- Open an issue for discussion
- Check existing issues and pull requests
- Review the documentation

Thank you for helping make SmartCompression better!
