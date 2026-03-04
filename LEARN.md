XGBoost:

An algorithm for regression & classification:

                    [Root]
             Feature_3 <= 2.7 ?
              Gain = 12.4
               /           \
              /             \
        Yes (L1)           No (L2)
         G=-35              G=18
         H=50               H=22
            |                  |
            |                  |
      --------------      --------------
      Split Level 2       Split Level 2
      --------------      --------------

     Feature_1 <= 5.1      Feature_4 <= 0.8
      Gain = 4.2            Gain = 3.7
        /     \              /      \
       /       \            /        \
    Leaf1     Leaf2      Leaf3      Leaf4
    w=-0.42   w=-0.15    w=0.18     w=0.33

How it works (Regression):
- Makes an initial prediction (default: 0.5)
- By building trees that define thresholds (if condition's) and computing `Gain` and `Similarity` we prune nodes 
- `Gain` is calculated by the similarity score of `left_node` + `right_node` - `root_node`
- We only split the tree further down if the gain is positive
- The output value for each node is:
  - Output Value = Sum of Residuals / Nb of residuals + λ
  - Where lambda is the param for putting a threshold on overfitting
- By recomputing the tree with a new learning rate we get closer and closer to the final prediction 
- Trees are balanced and incrementaly calculated by depth

How it works (Classification):
- Makes an initial prediction (default: 0.5)
- Diff from regression formula for similary score = Sum(Residuals)^2/Sum(Previous probability * (1-Previous probability)) +  λ
  - Sum(Previous probability * (1-Previous probability)) = Cover
- Same gain function
- Pruning is Gain - Gamma > 0

ROC AUC

In general we often see a dispiraty between true labels vs false labels in industry uses cases such as:
- fraud detection (way more normal transaction over real fraud transactions)
- disease screening 
- resume screening
- spam email filtering

The solution is to track metrics differently using a ROC curve (Receiver Operating Characteristics)
its a plot comparing true positive rate against false positive rate against different thresholds.
Shows the performance changes depending on threshold and helps us to choose the better thresholds.
The AUC (Area under the curve) measures the area under the ROC curbe
AUC is the probability that the model will rank a randomly chosen positive instance higher than a randomly chosen negative instance.
The closer it is to (0,1) the more the model accurately classifies true positive and false positive

The 3-Second Summary
AUC = 1.0: Perfect. The model sorted every single "Bad" item above the "Good" items.
AUC = 0.5: Useless. The model is just guessing (like flipping a coin).
AUC = 0.8: Good. If you pick one random "Bad" item and one random "Good" item, there is an 80% chance the model correctly ranked the "Bad" one as more suspicious.
![image](roc_curve.png)

Refresher:
Recall (TPR): TP/(TP+FN) correctly classified positive / all actual positives
FPR: FP/(FP+TN) incorrectly classified actual negatives / all actual negatives
Precision: TP/(TP+FP) correctly classified actual positive / everything classified as positive 

Precision-Recall (PR):
Important Note: When the disparity is extreme (e.g., 1 fraud for every 10,000 transactions), the ROC curve can sometimes look "too good" and be misleading. This is because the False Positive Rate (FPR) uses "Total Negatives" in the denominator. If there are millions of negatives, the FPR stays very small even if you have many false alarms.

In these cases, many practitioners prefer the Precision-Recall Curve, which ignores the "True Negatives" and focuses strictly on how many of your "positive" predictions were actually correct.

Important Note: When the disparity is extreme (e.g., 1 fraud for every 10,000 transactions), the ROC curve can sometimes look "too good" and be misleading. This is because the False Positive Rate (FPR) uses "Total Negatives" in the denominator. If there are millions of negatives, the FPR stays very small even if you have many false alarms.

In these cases, many practitioners prefer the Precision-Recall Curve, which ignores the "True Negatives" and focuses strictly on how many of your "positive" predictions were actually correct.

Algorithmic level improvement to disparity:
- Modifying the cost function so that missing true positive 