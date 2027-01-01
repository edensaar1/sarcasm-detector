---
title: "Stage 2: Does word order help, and which model uses it better"
---

## Self-Learning and Self-Check
### Question 1:
How many features could bigrams add for a vocabulary of 20,000 words? What risk does this create? 
**Answer:**
For a vocabulary of V words, there are V² possible bigrams because each of the two words has V possible choices. Therefore, 20,000 words could add up to 400,000,000 bigram features.
Although, in practice, CountVectorizer only adds bigrams found in the training data and can filter out rare ones using min_df.
Adding more features makes the model more complex and increases the risk of overfitting. Since many bigrams appear only a few times, the model may learn random patterns in the training data that do not generalize to new headlines.

### Question 2:
Why would a word like "the" get a low TF-IDF weight?
**Answer:**
Since headlines are short, the TF of “the” is likely to be low. However, “the” is a common English word that appears in many headlines, so its DF is likely to be high, resulting in a low IDF. Since both TF and IDF are relatively low, its TF-IDF weight is also likely to be low.

### Question 3:

When a headline contains "area man", which features are active in a model with single words + bigrams? Are these features independent of each other given the class? What does Naive Bayes assume about them?

**Answer:**
When a headline contains “area man”, three features are active:
the unigrams “area” and “man”, and the bigram “area man”.
These features are not independent given the class, because whenever “area man” appears, both “area” and “man” must also appear.
However, Naive Bayes assumes that all features are independent given the class, so it treats each of these features as a separate piece of evidence.

