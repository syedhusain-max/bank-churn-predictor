| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic regression | 0.795 | 0.507 | 46.56% | 55.41% | 0.506 |
| XGBoost | 0.874 | 0.738 | 60.98% | 69.18% | 0.648 |
| Neural network (Keras) | 0.867 | 0.726 | 59.71% | 67.54% | 0.634 |

Best model by PR-AUC: **XGBoost**. Test set: 1,500 customers, churn rate 20.3%.
Business view (XGBoost): contacting the riskiest **10%** of customers reaches **43%** of all churners; the riskiest **20%** reaches **65%**.
