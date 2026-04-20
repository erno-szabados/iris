ML classification example using scikit-learn
============================================

This project includes a small example that demonstrates training a logistic regression
classifier on the Iris dataset using scikit-learn.

The project uses astral labs uv instead of pip. Call uv -h for basic help.

Notes
=====

The **Iris Flower Dataset** is effectively the "Hello World" of the data science world. Introduced by British biologist Ronald Fisher in 1936, it remains the gold standard for teaching classification and pattern recognition because it is small, clean, and has a very clear signal.

## The Data at a Glance
The dataset consists of **150 samples** (50 from each of three species). For every sample, four physical features were measured in centimeters:

| Feature | Description |
| :--- | :--- |
| **Sepal Length** | The length of the outer "leaf-like" part of the flower. |
| **Sepal Width** | The width of the sepal. |
| **Petal Length** | The length of the inner, often more colorful petal. |
| **Petal Width** | The width of the petal. |

---

## The Three Species
The goal of most projects using this data is to differentiate between these three types of Iris flowers. They have distinct physical profiles that make them perfect for machine learning:

1.  **Iris Setosa:** The easiest to identify. Its petals are much smaller and narrower than the others, making it "linearly separable" (meaning a single straight line on a graph can perfectly isolate it).
2.  **Iris Versicolor:** The middle ground. Its features often overlap slightly with Virginica.
3.  **Iris Virginica:** Generally has the largest petals and sepals.

---

## What can you do with it?
Because it’s a classic, it is the perfect playground for several key data science tasks:

### 1. Classification (Supervised Learning)
The most common use is building a model that can look at the measurements of a "mystery" flower and predict which of the three species it is. 
* **Algorithms to try:** Logistic Regression, Decision Trees, or K-Nearest Neighbors (KNN).
* **The Challenge:** Achieving 100% accuracy on Setosa is easy; the real test is how well your model distinguishes between Versicolor and Virginica.

### 2. Clustering (Unsupervised Learning)
Imagine you *don't* have the labels (the species names). You can use algorithms like **K-Means Clustering** to see if the computer can naturally group the 150 samples into three distinct clusters based only on their measurements.

### 3. Dimensionality Reduction
Since there are four features, you can't easily graph them all at once (we live in a 3D world). You can use a technique called **PCA (Principal Component Analysis)** to "squash" those four features down into two dimensions while keeping most of the information. This lets you visualize how the different species cluster together on a simple 2D plot.

### 4. Exploratory Data Analysis (EDA)
It’s a great dataset for practicing visualization. You can create **Pair Plots** (a grid of scatter plots) to see which pairs of features (like Petal Length vs. Petal Width) show the clearest separation between the species.
