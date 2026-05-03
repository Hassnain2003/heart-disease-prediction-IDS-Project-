#!/usr/bin/env python3
"""Exploratory Data Analysis for Heart Disease dataset.
Saves plots to the local directory.
"""
import os
from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def main():
    base = Path(__file__).resolve().parent
    csv_path = base / "heart.csv"
    if not csv_path.exists():
        print(f"Dataset not found at {csv_path}. Place heart.csv next to eda.py")
        return

    df = pd.read_csv(csv_path)
    print("Shape:", df.shape)
    print("\nInfo:")
    print(df.info())
    print("\nDescribe:\n", df.describe())

    # Missing and duplicates
    print("\nMissing values per column:\n", df.isnull().sum())
    dup_count = df.duplicated().sum()
    print("\nDuplicate rows:", dup_count)

    sns.set(style="whitegrid")
    out = base

    # a) Target class distribution
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(x="target", data=df)
    ax.set_title("Target Class Distribution")
    plt.tight_layout()
    target_file = out / "eda_target_distribution.png"
    plt.savefig(target_file)
    plt.close()
    print(f"Saved target distribution to {target_file}")
    print_summary_target(df)

    # b) Age distribution by target
    plt.figure(figsize=(7, 4))
    ax = sns.histplot(data=df, x="age", hue="target", bins=20, kde=True, element="step")
    ax.set_title("Age Distribution by Target")
    plt.tight_layout()
    age_file = out / "eda_age_distribution.png"
    plt.savefig(age_file)
    plt.close()
    print(f"Saved age distribution to {age_file}")
    print_summary_age(df)

    # c) Correlation heatmap
    plt.figure(figsize=(10, 8))
    corr = df.corr(numeric_only=True)
    ax = sns.heatmap(corr, annot=False, cmap="coolwarm", square=True)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    corr_file = out / "eda_correlation_heatmap.png"
    plt.savefig(corr_file)
    plt.close()
    print(f"Saved correlation heatmap to {corr_file}")
    print_summary_correlation(corr)

    # d) Chest pain type vs target
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(x="cp", hue="target", data=df)
    ax.set_title("Chest Pain Type vs Target")
    plt.tight_layout()
    cp_file = out / "eda_cp_vs_target.png"
    plt.savefig(cp_file)
    plt.close()
    print(f"Saved chest pain vs target to {cp_file}")
    print_summary_cp(df)

    # e) Pairplot
    pair_features = ["age", "thalach", "chol", "trestbps", "target"]
    g = sns.pairplot(df[pair_features], hue="target", diag_kind="hist")
    pair_file = out / "eda_pairplot.png"
    g.fig.suptitle("Pairplot of Key Features", y=1.02)
    g.fig.savefig(pair_file)
    plt.close()
    print(f"Saved pairplot to {pair_file}")
    print("EDA completed.")


def print_summary_target(df: pd.DataFrame):
    counts = df["target"].value_counts()
    print("Target counts:")
    print(counts)
    print("Summary: Classes appear reasonably balanced if counts are close.")


def print_summary_age(df: pd.DataFrame):
    print("Age median by target:")
    print(df.groupby("target")["age"].median())
    print("Summary: Check if older patients show higher disease incidence.")


def print_summary_correlation(corr):
    # print a few notable correlations
    if "target" in corr:
        sorted_corr = corr["target"].drop("target").sort_values()
        print("Top correlations with target (neg -> pos):")
        print(sorted_corr)
    else:
        print("No 'target' in correlation matrix")


def print_summary_cp(df: pd.DataFrame):
    tab = pd.crosstab(df["cp"], df["target"])
    print("Chest pain vs target counts:")
    print(tab)
    print("Summary: Different chest pain types show different disease rates.")


if __name__ == "__main__":
    main()
