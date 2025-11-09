{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# AI Assessment Notebook\n",
    "Author: Your Name\n",
    "Date: 2025-11-09\n",
    "\n",
    "This notebook covers Part 1 (Theoretical), Part 2 (Practical), Part 3 (Ethics & Optimization), and includes a bonus deployment snippet."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Part 1: Theoretical Understanding"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 1. Short Answer Questions\n",
    "\n",
    "**Q1: Primary differences between TensorFlow and PyTorch**\n",
    "\n",
    "- TensorFlow: Graph-based (static), better for production and deployment.\n",
    "- PyTorch: Eager execution (dynamic), easier debugging, preferred for research and prototyping.\n",
    "\n",
    "**Q2: Use cases for Jupyter Notebooks in AI**\n",
    "1. Prototyping models quickly.\n",
    "2. Data exploration and visualization with Pandas, Matplotlib, and Seaborn.\n",
    "\n",
    "**Q3: How spaCy enhances NLP tasks**\n",
    "- Provides tokenization, lemmatization, POS tagging, NER.\n",
    "- Handles complex language rules faster and more reliably than custom string operations."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2. Comparative Analysis: Scikit-learn vs TensorFlow\n",
    "\n",
    "| Aspect | Scikit-learn | TensorFlow |\n",
    "|--------|--------------|-----------|\n",
    "| Target Applications | Classical ML (SVM, Decision Trees) | Deep Learning (CNNs, RNNs, Transformers) |\n",
    "| Ease for Beginners | Very beginner-friendly | Slightly steeper learning curve |\n",
    "| Community Support | Large, stable | Large, fast-growing |\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Part 2: Practical Implementation"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Task 1: Classical ML with Scikit-learn (Iris Dataset)"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "# Import libraries\n",
    "import pandas as pd\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.preprocessing import LabelEncoder\n",
    "from sklearn.tree import DecisionTreeClassifier\n",
    "from sklearn.metrics import accuracy_score, precision_score, recall_score\n",
    "from sklearn.datasets import load_iris\n",
    "\n",
    "# Load dataset\n",
    "iris = load_iris()\n",
    "X = iris.data\n",
    "y = iris.target\n",
    "\n",
    "# Split data\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
    "\n",
    "# Train Decision Tree\n",
    "clf = DecisionTreeClassifier()\n",
    "clf.fit(X_train, y_train)\n",
    "\n",
    "# Predictions\n",
    "y_pred = clf.predict(X_test)\n",
    "\n",
    "# Evaluation\n",
    "print(\"Accuracy:\", accuracy_score(y_test, y_pred))\n",
    "print(\"Precision:\", precision_score(y_test, y_pred, average='macro'))\n",
    "print(\"Recall:\", recall_score(y_test, y_pred, average='macro'))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Task 2: Deep Learning with TensorFlow (MNIST CNN)"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "import tensorflow as tf\n",
    "from tensorflow.keras import layers, models\n",
    "import matplotlib.pyplot as plt\n",
    "import numpy as np\n",
    "\n",
    "# Load MNIST\n",
    "mnist = tf.keras.datasets.mnist\n",
    "(X_train, y_train), (X_test, y_test) = mnist.load_data()\n",
    "X_train, X_test = X_train / 255.0, X_test / 255.0\n",
    "\n",
    "# Build CNN model\n",
    "model = models.Sequential([\n",
    "    layers.Reshape((28,28,1), input_shape=(28,28)),\n",
    "    layers.Conv2D(32, (3,3), activation='relu'),\n",
    "    layers.MaxPooling2D((2,2)),\n",
    "    layers.Conv2D(64, (3,3), activation='relu'),\n",
    "    layers.MaxPooling2D((2,2)),\n",
    "    layers.Flatten(),\n",
    "    layers.Dense(64, activation='relu'),\n",
    "    layers.Dense(10, activation='softmax')\n",
    "])\n",
    "\n",
    "# Compile model\n",
    "model.compile(optimizer='adam',\n",
    "              loss='sparse_categorical_crossentropy',\n",
    "              metrics=['accuracy'])\n",
    "\n",
    "# Train model\n",
    "model.fit(X_train, y_train, epochs=5, validation_split=0.1)\n",
    "\n",
    "# Evaluate\n",
    "test_loss, test_acc = model.evaluate(X_test, y_test)\n",
    "print(\"Test accuracy:\", test_acc)\n",
    "\n",
    "# Visualize predictions\n",
    "for i in range(5):\n",
    "    plt.imshow(X_test[i], cmap='gray')\n",
    "    plt.title(f\"Prediction: {np.argmax(model.predict(X_test[i:i+1]))}\")\n",
    "    plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Task 3: NLP with spaCy (Amazon Reviews)"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "import spacy\n",
    "\n",
    "# Load English model\n",
    "nlp = spacy.load(\"en_core_web_sm\")\n",
    "\n",
    "# Sample reviews\n",
    "reviews = [\n",
    "    \"I love the Apple iPhone 13, it works perfectly!\",\n",
    "    \"Samsung Galaxy S21 has a great battery life.\"\n",
    "]\n",
    "\n",
    "for review in reviews:\n",
    "    doc = nlp(review)\n",
    "    print(\"Entities:\", [(ent.text, ent.label_) for ent in doc.ents])\n",
    "    # Simple rule-based sentiment\n",
    "    sentiment = \"Positive\" if any(word in review.lower() for word in [\"love\",\"great\"]) else \"Negative\" if any(word in review.lower() for word in [\"bad\",\"poor\"]) else \"Neutral\"\n",
    "    print(\"Sentiment:\", sentiment)\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Part 3: Ethics & Optimization\n",
    "\n",
    "### Ethical Considerations\n",
    "- MNIST: Handwriting bias. TensorFlow Fairness Indicators can monitor performance across digit styles.\n",
    "- Amazon Reviews: Brand/review bias. spaCy rules can balance entity representation.\n",
    "\n",
    "### Troubleshooting Tips\n",
    "- Ensure correct input shapes for CNN.\n",
    "- Use `sparse_categorical_crossentropy` for integer labels.\n",
    "- Check optimizer and learning rate settings."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Bonus Task: Streamlit Deployment Snippet\n",
    "```python\n",
    "import streamlit as st\n",
    "from PIL import Image\n",
    "import numpy as np\n",
    "import tensorflow as tf\n",
    "\n",
    "model = tf.keras.models.load_model(\"mnist_cnn.h5\")\n",
    "\n",
    "st.title(\"MNIST Digit Classifier\")\n",
    "uploaded_file = st.file_uploader(\"Upload an image\", type=[\"png\",\"jpg\"])\n",
    "if uploaded_file:\n",
    "    img = Image.open(uploaded_file).convert(\"L\").resize((28,28))\n",
    "    img_array = np.array(img)/255.0\n",
    "    prediction = np.argmax(model.predict(img_array.reshape(1,28,28)))\n",
    "    st.write(f\"Predicted digit: {prediction}\")\n",
    "```"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.11"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
