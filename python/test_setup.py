#!/usr/bin/env python3
"""
Test script to verify all dependencies are installed
Run this to confirm your environment is ready
"""

import sys

print("=" * 60)
print("ENVIRONMENT VERIFICATION")
print("=" * 60)

# Check Python version
print(f"\n✓ Python Version: {sys.version}")

# Check required libraries
libraries = [
    'pandas', 'numpy', 'sklearn', 'sqlalchemy', 'sqlite3',
    'mlxtend', 'scipy', 'statsmodels', 'matplotlib', 'seaborn'
]

print("\n✓ Checking Libraries:")
all_good = True
for lib in libraries:
    try:
        if lib == 'sklearn':
            __import__('sklearn')
        elif lib == 'sqlite3':
            __import__('sqlite3')
        else:
            __import__(lib)
        print(f"  ✓ {lib.upper()}")
    except ImportError as e:
        print(f"  ✗ {lib.upper()} - NOT INSTALLED")
        all_good = False

print("\n" + "=" * 60)
if all_good:
    print("✓ SETUP COMPLETE - Ready to proceed!")
else:
    print("✗ Some libraries missing - run: pip install -r requirements.txt")
print("=" * 60)