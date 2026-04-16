from setuptools import setup, find_packages

setup(
    name="antigravity",
    version="1.0.0",
    description="AI-Powered Security Intelligence Platform",
    author="Ian Alvarez",
    author_email="ian@mitwpu.edu.in",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "xgboost>=2.0.0",
        "imbalanced-learn>=0.11.0",
        "tensorflow>=2.13.0",
        "streamlit>=1.28.0",
        "plotly>=5.18.0",
    ],
)
