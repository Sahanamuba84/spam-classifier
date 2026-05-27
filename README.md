"# spam-classifier" 
"# spam-classifier" 
---

## 🚀 Setup & Run

**1. Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/spam-classifier.git
cd spam-classifier
```

**2. Install dependencies**
```bash
pip install scikit-learn pandas numpy matplotlib seaborn
```

**3. Download dataset**

Download `spam.csv` from [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) and place it in the project folder.

**4. Run the pipeline**
```bash
python spam_classifier.py
```

---

## 🔍 Sample Predictions

| Message | Prediction |
|---------|-----------|
| Congratulations! You have won a FREE iPhone! | 🔴 SPAM |
| Hey, can we reschedule our meeting to 3pm? | 🟢 HAM |
| URGENT: Your bank account has been compromised! | 🔴 SPAM |
| I'll be home late tonight, don't wait up. | 🟢 HAM |
| You have been selected for a cash prize of $5000! | 🔴 SPAM |

---

## 🛠️ Technologies Used

- **Language:** Python 3.7+
- **Libraries:** scikit-learn, pandas, numpy, matplotlib, seaborn
- **Algorithm:** TF-IDF Vectorisation + Linear SVM
- **Dataset:** UCI SMS Spam Collection (via Kaggle)

---

## 📈 Key Results

- ✅ **98.83% Accuracy** on 1,115 test messages
- ✅ **100% Precision** — zero legitimate messages blocked
- ✅ **91.28% Recall** — catches 9 out of 10 spam messages
- ✅ **F1 Score: 0.9544** — best balance of precision and recall

---

## 👩‍💻 Author

**Sahana M**  
B.E / B.Tech — Machine Learning Assignment
