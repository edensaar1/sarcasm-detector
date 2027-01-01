---
title: "Stage 1: Can word count detect sarcasm?"
---

## Self-Learning and Self-Check

### 1. Bag-of-Words

**Question:** What information is lost in a bag-of-words representation? Give a headline where it matters.

Bag-of-Words (BoW) ignores word order and the relationships between words. As a result, two sentences containing the same words with the same frequencies will have identical representations, even if their meanings are different.

For example: "The movie was good, not bad." and "The movie was bad, not good."

Both sentences contain exactly the same words with the same frequencies, but express opposite opinions. In the first sentence, *not* modifies *bad*, while in the second, it modifies *good*. Since BoW ignores the relationships between words, it cannot distinguish between these meanings.

### 2. Laplace smoothing

**Question:** Why is smoothing needed when a test headline contains a word never seen in training sarcastic headlines?

Smoothing is needed to prevent zero probabilities in Multinomial Naive Bayes.

For example, suppose a test headline contains three words: "great fantastic news." If "fantastic" never appeared in sarcastic training headlines, its probability is zero:

$$
P(\text{headline}\mid S)=P(\text{great}\mid S)\cdot 0\cdot P(\text{news}\mid S)=0.
$$

where $S$ represents the sarcastic class.

This makes the entire headline's likelihood for the sarcastic class zero, even if the other words strongly suggest sarcasm.

Laplace smoothing solves this problem by adding 1 to each word count, so no word in the training vocabulary has a probability of zero.

$$
P(w\mid c)=\frac{\operatorname{Count}(w,c)+1}{\operatorname{TotalWords}(c)+|V|}
$$

where $|V|$ is the number of unique words in the training vocabulary.

### 3. Discriminative words

**Question:** Why is sorting words by $P(\text{word}\mid\text{sarcastic})$ alone a poor way to find the words that indicate sarcasm?

Sorting words by $P(w\mid S)$ alone is a poor way to identify words that indicate sarcasm because it only measures how common a word is in sarcastic headlines, without considering its frequency in non-sarcastic headlines. A word might be common in both sarcastic and non-sarcastic headlines and therefore provide little to no information for distinguishing between the two classes.

### 4. Costs and class priors

**Question:** Show that changing the misclassification costs has the same effect on the decision as changing the class prior.

Let $S$ be the sarcastic class, $N$ the non-sarcastic class, and $x$ the input headline.

For standard Naive Bayes with equal costs, the model classifies a headline as sarcastic if:

$$
P(S\mid x)>P(N\mid x).
$$

Applying Bayes' rule and rearranging:

$$
\frac{P(x\mid S)}{P(x\mid N)}>\frac{P(N)}{P(S)}.
$$

Let $C_{FP}$ be the cost of predicting sarcastic when the headline is actually non-sarcastic, and $C_{FN}$ be the cost of predicting non-sarcastic when the headline is actually sarcastic. We assume that the cost of correct classifications is zero.

When misclassification costs are unequal, we want to choose the class with the lowest expected cost. The model predicts sarcastic if:

$$
C_{FP}P(N\mid x)<C_{FN}P(S\mid x).
$$

Applying Bayes' rule and rearranging:

$$
\frac{P(x\mid S)}{P(x\mid N)}>\frac{C_{FP}P(N)}{C_{FN}P(S)}.
$$

In both cases, the left-hand side of the inequality remains the same. The only difference is that in the second case, the class prior ratio is multiplied by the misclassification cost ratio.

Define modified class priors using the normalization factor $Z=C_{FN}P(S)+C_{FP}P(N)$:

$$
P'(S)=\frac{C_{FN}P(S)}{Z},\qquad
P'(N)=\frac{C_{FP}P(N)}{Z}.
$$

Substituting the new class priors into the standard decision rule, we obtain:

$$
\frac{P(x\mid S)}{P(x\mid N)}>\frac{P'(N)}{P'(S)}
=\frac{C_{FP}P(N)}{C_{FN}P(S)}.
$$

This is exactly the decision rule with unequal misclassification costs.

## 1. Data

| Statistic | Before removal | After removal |
| --- | ---: | ---: |
| Number of samples | 28,619 | 28,503 |
| Non-sarcastic samples | 14,985 | 14,951 |
| Sarcastic samples | 13,634 | 13,552 |
| Non-sarcastic balance | 52.36% | 52.45% |
| Sarcastic balance | 47.64% | 47.55% |
| Number of duplicates | 116 | 0 |

Duplicate headlines were removed before splitting the data into training (80%), validation (10%), and test (10%) sets using stratified sampling. Only the headline text was used to avoid data leakage from article URLs.

**Initial observations from the first 20 headlines in each class:**

- Sarcastic headlines tend to describe unrealistic, exaggerated, or unlikely events, whereas non-sarcastic headlines generally describe situations that are more realistic.

- Neither class seems to have specific words that can clearly tell us whether a headline belongs to that class.

- The relationships between words and the overall context of a headline seem to be more useful for distinguishing between the two classes. For example, the phrase "FBI raids" is not sarcastic on its own, nor is the word "fridge." However, when combined in the headline "FBI raids fridge," they create an absurd situation that makes the headline sarcastic.

## 2. Naive Bayes

We trained a Multinomial Naive Bayes classifier using scikit-learn's MultinomialNB on word counts, with uniform class priors (`fit_prior=False`).

The model achieved **85.12% validation accuracy**.

### Most distinctive words

The words are ranked by the log-likelihood ratio $\log P(w\mid S)-\log P(w\mid N)$.

![The 15 most distinctive words for each class, ranked by their log-likelihood ratio.](figures/stage1_distinctive_words.png)

*Figure 1: The 15 most distinctive words for each class, ranked by their log-likelihood ratio.*

### Interpretation

Some of the most distinctive words may suggest that the model has learned patterns related to sarcasm. For example, the word *clearly* can be used to express irony. However, most of the words seem to be related to the topics and writing styles of the two websites rather than sarcasm itself.

All the sarcastic headlines come from The Onion, a satirical news website, and all the non-sarcastic headlines come from HuffPost.

Words such as *jenner*, *kardashian*, *corden*, *noah*, and *trevor* are related to celebrities and entertainment, which are common topics covered by HuffPost. The same applies to words such as *trans*, *lgbtq*, *lgbt*, *queer*, and *transgender*, which are related to the website's coverage of social issues and identity.

Similarly, words such as *area*, *neighborhood*, and *coworkers* are not necessarily sarcastic. Their association with the sarcastic class may come from The Onion's tendency to write satirical stories about ordinary situations and everyday life.

The words *fucking*, *fuck*, and *shit* may indicate a more informal and less restrained writing style. Another interesting observation is that the words *onion* and *huffpost* are among the most distinctive words of their respective classes. If these words refer to the websites themselves, it suggests that the model may have learned to recognize which website a headline comes from.

## 3. Unequal costs

We assume that labeling a real headline as sarcastic is three times more costly than missing a sarcastic headline. Therefore, we set $C_{FP}=3$ and $C_{FN}=1$. Correct classifications have zero cost.

### Bayes-derived threshold

Under the Bayes decision rule, the model classifies a headline as sarcastic if the expected cost of predicting sarcastic is lower than the expected cost of predicting non-sarcastic:

$$
C_{FP}P(N\mid x)<C_{FN}P(S\mid x).
$$

Since $P(N\mid x)=1-P(S\mid x)$, we obtain:

$$
C_{FP}(1-P(S\mid x))<C_{FN}P(S\mid x).
$$

Rearranging, we obtain the Bayes-derived decision threshold:

$$
P(S\mid x)>\frac{C_{FP}}{C_{FP}+C_{FN}}=\frac{3}{3+1}=0.75.
$$

The model predicts sarcastic if $P(S\mid x)>0.75$, and non-sarcastic otherwise.

### Best validation threshold and comparison

The empirical threshold is found by testing different thresholds on the validation set and choosing the one with the lowest total cost.

| Metric | Default | Theoretical | Empirical |
| --- | ---: | ---: | ---: |
| Threshold | 0.5 | 0.75 | 0.8307 |
| Validation accuracy | 85.12% | 83.09% | 81.33% |
| Precision | 85.13% | 91.22% | 93.27% |
| Recall | 83.25% | 71.29% | 65.46% |
| Total cost | 818 | 668 | 660 |

![Total misclassification cost by decision threshold.](figures/stage1_threshold_costs.png)

*Figure 2: Total misclassification cost and its decomposition into false positive and false negative costs across decision thresholds.*

The empirical threshold is higher than the theoretical threshold, indicating that the two thresholds do not agree numerically. However, the difference in total misclassification cost is relatively small: the theoretical threshold achieved a cost of 668, while the empirical threshold achieved 660.

If the model's predicted probabilities were accurate, we would expect the two thresholds to give similar results. The difference between them suggests that Naive Bayes might not estimate these probabilities perfectly.

One possible reason is the independence assumption of Naive Bayes. In reality, words in a headline are often related, but the model treats them as independent. This can make the model too confident in some predictions. However, the difference could also be caused by the limited size of the validation set.

## 4. Learning curve

We trained the Multinomial Naive Bayes classifier on increasingly large subsets of 500, 1,000, 2,000, 5,000, and 22,803 headlines. Each model was evaluated on the same validation set.

![Validation accuracy as a function of training set size.](figures/stage1_learning_curve.png)

*Figure 3: Validation accuracy as a function of training set size.*

The learning curve shows that validation accuracy consistently improves as the training set grows, increasing from 72.95% with 500 headlines to 85.12% with the full training set.

Although the rate of improvement becomes more gradual, the curve does not clearly plateau within the tested range. This suggests that additional training data could potentially improve performance further.

## 5. Prediction vs. result

**Prediction.** We expect the model to achieve reasonable validation accuracy and perform better than the baseline, but with some limitations.

The relatively large and balanced dataset and the removal of duplicates may help the model generalize and reduce the risk of overfitting. In addition, Multinomial Naive Bayes is a relatively simple model, which also reduces the risk of overfitting.

However, the conditional independence assumption of Naive Bayes and the information loss in Bag of Words may limit the model's accuracy, since our initial observations suggest that word relationships and context are important for detecting sarcasm.

**Result.** As we expected, Naive Bayes performed reasonably well, achieving 85.12% validation accuracy. This shows that word frequencies alone can help distinguish between sarcastic and non-sarcastic headlines, even without considering word order or context.

The learning curve also matched our expectations, as accuracy improved when more training data was used. However, the curve did not completely flatten.

When we increased the decision threshold, precision improved while recall and accuracy decreased. The empirical threshold of 0.8307 gave the lowest total cost (660), slightly better than the theoretical threshold of 0.75 (668).

## AI-use disclosure

AI was used to further explain concepts from the reading materials and to help improve the wording and structure of our own answers. AI was also used to shorten the report according to the required sections and convert it to Markdown.
