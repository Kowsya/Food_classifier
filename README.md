# FoodAI – Indian Food Nutrition Classification and Query Intent Prediction

A machine learning and NLP project that analyses Indian food nutrition and classifies food-related user queries using traditional machine learning and a fine-tuned Transformer model.

**Author:** Kowsya Mutkundu  
**Student ID:** 25P0620007  
**Domain:** Food & Nutrition  
**Deployment:** Render

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-success)](https://food-classifier-lwh8.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.x-blue)](https://www.python.org/)
[![Hugging Face](https://img.shields.io/badge/Model-DistilBERT-yellow)](https://huggingface.co/distilbert/distilbert-base-uncased)

## 1. Live Application

**Try the deployed application:**

https://food-classifier-lwh8.onrender.com

The application is deployed using Render. The service may take some time to respond if it has been inactive.

## 2. Project Overview

FoodAI focuses on understanding Indian food nutrition and classifying user queries related to nutritional information.

The project contains two complementary machine learning tasks:

1. **Food Nutrition Classification:** Classifies Indian dishes into Healthy, Moderate, and Unhealthy categories using nutritional values and traditional machine learning.
2. **Food Query Intent Classification:** Uses a fine-tuned DistilBERT model to identify what nutritional information a user is asking about.

The goal is to make Indian food nutrition information easier to explore through machine learning and natural language processing.

## 3. Project Tasks

### Task 1 – Food Nutrition Classification

The first task uses nutritional information to classify Indian dishes into three categories:

- Healthy
- Moderate
- Unhealthy

The `food_classifier.ipynb` notebook implements the classification process from scratch and compares machine learning models.

**Best-performing model:** Logistic Regression

**Test accuracy:** 97.5%

**Test set:** 203 samples

### Task 2 – NLP Query Intent Classification

The second task uses a pretrained Transformer model to understand food-related questions.

**Pretrained model:** `distilbert-base-uncased`

The model is fine-tuned to classify user queries into seven categories:

| Class | Intent |
|---|---|
| 1 | Calories |
| 2 | Protein |
| 3 | Fat |
| 4 | Carbohydrates |
| 5 | Fibre |
| 6 | Vitamins and Minerals |
| 7 | General Health / Is this healthy? |

The `foodAI.ipynb` notebook contains the dataset preparation, synthetic query generation, tokenization, fine-tuning and evaluation process.

**Test accuracy:** Approximately 100%

**Test set:** 398 samples

## 4. Dataset

The project uses the Indian Food Nutritional Values dataset.

**Dataset source:**  
https://www.kaggle.com/datasets/batthulavinay/indian-food-nutrition

The dataset is based on the Anuvaad Indian Nutrient Database.

### Original Dataset

- Approximately 1,014 Indian dishes.
- 12 nutritional columns.
- Includes nutritional information such as calories, protein, fat, carbohydrates and fibre.

### Synthetic Query Dataset

A separate intent-classification dataset was generated using dish names from the original dataset.

- Total examples: 3,976
- Number of classes: 7
- Generated using template-based food-related questions.

The synthetic dataset was used to fine-tune DistilBERT for query-intent classification.

## 5. Model Performance Comparison

| Metric | From-Scratch Classifier | Fine-Tuned DistilBERT |
|---|---|---|
| Notebook | `food_classifier.ipynb` | `foodAI.ipynb` |
| Task | 3-class nutrition classification | 7-class query-intent classification |
| Best model | Logistic Regression | DistilBERT |
| Test accuracy | 97.5% | Approximately 100% |
| Test samples | 203 | 398 |

**Note:** These accuracy values belong to two different classification tasks and test sets. They should not be interpreted as a direct comparison of model superiority.

## 6. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Hugging Face Transformers
- DistilBERT
- PyTorch
- Tokenizers
- Jupyter Notebook
- Google Colab
- Render

## 7. Project Workflow

1. Load the Indian food nutrition dataset.
2. Explore nutritional features and clean the data.
3. Define nutritional category thresholds.
4. Train and evaluate traditional machine learning classifiers.
5. Generate synthetic food-related user queries.
6. Assign seven intent labels.
7. Tokenize the text using the DistilBERT tokenizer.
8. Fine-tune the pretrained DistilBERT model for five epochs.
9. Evaluate the model using accuracy, classification report and confusion matrix.
10. Compare model performance and test local predictions.
11. Deploy the application using Render.

## 8. Repository Structure

```text
FoodAI/
│
├── food_classifier.ipynb
├── foodAI.ipynb
├── Indian_Food_Nutrition_Processed.csv
├── app.py
├── requirements.txt
├── README.md
│
└── screenshots/
    ├── dataset_loaded.png
    ├── label_distribution.png
    ├── training_results.png
    ├── confusion_matrix.png
    ├── model_comparison.png
    └── prediction_test.png
```

*The structure above is illustrative. Actual filenames and folders may differ depending on the files included in the repository.*

## 9. Running the Project

### Google Colab

1. Open Google Colab.
2. Upload or clone the project repository.
3. Open the required notebook.
4. Install the required dependencies.
5. Run the notebook cells in sequence.

For the NLP notebook, install the main libraries:

```python
!pip install transformers datasets torch scikit-learn pandas matplotlib seaborn
```

For the from-scratch classification notebook, the main libraries include:

```python
!pip install pandas numpy scikit-learn matplotlib seaborn
```

### Running the Web Application Locally

Clone the repository:

```bash
git clone https://github.com/Kowsya/FoodAI.git
cd FoodAI
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application using the appropriate entry point:

```bash
python app.py
```

The exact startup command depends on the web framework used in the deployed application.

## 10. Deployment

The project is deployed using **Render**.

**Live URL:**  
https://food-classifier-lwh8.onrender.com

The deployed application provides access to the food classification project through a web interface.

## 11. Screenshots and Results

The following screenshots document the development and evaluation process:

- Original dataset loaded with 1,014 dishes.
- Synthetic query generation and seven intent labels.
- Dataset size and label distribution.
- Training, validation and testing split.
- DistilBERT tokenizer and pretrained model configuration.
- Five-epoch fine-tuning logs.
- Test classification report.
- Confusion matrix.
- Nutritional category distribution.
- Model comparison results.
- Local prediction examples.

## 12. Limitations

- The query-intent dataset is synthetically generated using templates.
- High accuracy on synthetic queries does not necessarily indicate equivalent performance on real-world user questions.
- Nutritional thresholds are simplified and may not reflect individual dietary requirements.
- The model identifies query intent; it is not a substitute for a complete nutritional assessment.
- FoodAI does not provide personalised medical or dietary advice.

## 13. Future Improvements

- Add more diverse real-world food-related queries.
- Improve generalisation across different Indian languages.
- Expand the dataset with additional Indian dishes.
- Improve nutritional classification and evaluation.
- Integrate more detailed nutritional explanations.
- Improve the deployed interface.

## 14. Conclusion

FoodAI demonstrates the use of traditional machine learning and Transformer-based NLP for Indian food nutrition applications.

The project combines three-class nutritional classification with seven-class query-intent detection using a fine-tuned DistilBERT model.

It provides practical experience in dataset preparation, synthetic data generation, machine learning, NLP, Transformer fine-tuning, model evaluation and cloud deployment.

## 15. Author

**Kowsya Mutkundu**  
Student ID: 25P0620007  
M.Sc. Artificial Intelligence

## 16. Project Links

- **Live Application:** https://food-classifier-lwh8.onrender.com
- **Dataset:** https://www.kaggle.com/datasets/batthulavinay/indian-food-nutrition
- **Pretrained Model:** https://huggingface.co/distilbert/distilbert-base-uncased
