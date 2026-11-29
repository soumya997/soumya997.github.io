---
layout: post
title: "Transformers Notes"
subtitle: going over PE, MHA, Masked Attention, Time Com...
cover-img: /assets/img/kaggle_banner.png
thumbnail-img: ../assets/img/tranformers_thumbnail.png
share-img: ../assets/img/tranformers_thumbnail.png
tags: [Transformers, PE, MHA, Self-attention, Basics]
---


## Positional Encoding:
1. have sentence ["i", "love", "ai"]
2. then have each word assign an id ["1", "4", "9"] from your vocabulary
3. then get embedding vector (of size d_model=4) assigned to each id. Final vector is of size (seq_len, d_model)
4. positional embedding will give a same size array as embedding vector (seq_len, d_model). Means for each word we get a vector of size d_model.
5. Finally embedding vector and positional embedding being added.

Intuition behind PE:
<div style="text-align: center;">
	<img src="../assets/img/trf1.png">
</div>
- The formula is a simple **sin** and **cos**, with a slightly more complex expression for the angle.
- $pos$ is the position of each word in the sentence, starting from 0 (e.g., "I love AI" → $pos$: 0, 1, 2).
- **Each word** gets its own positional encoding (PE) vector of size $d_{model}$, with shape $(1, d_{model})$.
- This vector is filled in **pairs** of slots, and $i$ is the index of each sin-cos pair. It goes from $0$ to $\frac{d_{model}}{2} - 1$.
- For example, if $d_{model} = 4$, the vector has 4 slots, which form 2 pairs ($i = 0, 1$). In each pair, one slot is filled using sin and the other using cos.

<div style="text-align: center;">
<img src="../assets/img/trf2.png">
</div>

### How to read it

![Transformer Architecture: The Positional Encoding - Amirhossein  Kazemnejad's Blog](https://kazemnejad.com/img/transformer_architecture_positional_encoding/positional_encoding.png)


- **Each row = $pos$** (one word position, 0 to 50)
- **Each column = one slot** ("Depth", 0 to 127), so $d_{model} = 128$
- **Pair number:** $i = \lfloor \text{depth}/2 \rfloor$, so $i$ goes from 0 to 63
- **Color = the sin or cos value:** blue ≈ $+1$, white ≈ $0$, red ≈ $-1$

What you see, left to right

| Region (depth) | $i$    | What it looks like          | Why                                        |
| -------------- | ------ | --------------------------- | ------------------------------------------ |
| Left (0–20)    | small  | Busy red/blue checkerboard  | Values change **fast** from row to row     |
| Middle (20–60) | medium | Wide, smooth, slanted bands | Values change **slowly**                   |
| Right (60–127) | large  | Plain vertical stripes      | Values **barely change** over 50 positions |

Why stripes on the right?
For large $i$, the denominator is huge, so the angle is close to 0:

- Even slots: $\sin(\text{tiny}) \approx 0$ → **white**
- Odd slots: $\cos(\text{tiny}) \approx 1$ → **dark blue**


value from left changes quickly, in the middle its changing but slowly finally in the right its getting saturated to plain vertical strips. 


#### Summery:
1. PE is a vector added to the embedding vector of each word to inject the position information of each word.
2. The PE eqn has two variables $pos$ and $i$
	1. $pos$ : index of each word
	2. $i$ : pair index in the PE vector.
3. In the PE vector, even index is sin and cos in odd. 
4. sin and cos is the function of $pos$ and $i$.
5. $pos$ is in the numerator, so as it increases, $\theta$ increases (for a fixed $i$). The sin and cos values then oscillate between $-1$ and $+1$.
6. $i$ is in the exponent of the denominator. For a fixed $pos$, as $i$ increases, the denominator increases, so $\theta$ decreases (moving towards zero).

<div style="text-align: center;">
<img src="../assets/img/trf3.png"  width="500">
</div>

so, as the $i$ increases, it takes more time to get back to the phase it started with. because of which you see the only lack and white bars at the end.

## MHA:

> self-attention is nothing but the dot product.

Read if you dont understand the diagram
* $x_1, x_2, \dots, x_T$ are the word embeddings, each of size $1 \times d$.
* The dot product $x_1 x_2^\top$ gives a scalar score, $a_{ij}$ dimention is $1\times1$.
* Taking $x_1$ against all $T$ words gives $1 \times T$ scores. Applying softmax gives $a_{1,1}, \dots, a_{1,T}$.
* Repeating this for all $T$ words gives a $T \times T$ attention weight matrix, in which each row sums to 1.
<div style="text-align: center;">
<img src="../assets/img/trf4.png"  width="500">
	</div>
**ZOOM IN if needed**

#### Self Attention from Transformer paper:
- Same as the $A_i$ formula.
- The softmax part is a matrix of size $T \times T$, and $V$ is a matrix of size $T \times d_v$.
- Think of $a_{ij}$ as the **attention score** and $\Large A_i$ as the **embedding of word $i$**, mixed with context from other words. Here $a_{ij}$ is a weight (importance score) that tells how much influence word $x_j$ should have on word $x_i$.
- Here, $\Large a_i = [a_{i1}, \dots, a_{iT}]$ is one row of the $T \times T$ matrix, a **$1 \times T$ vector**, where $T$ is the sequence length.
- $\Large a_{ij}$ is a single number in the row $\Large a_i$.
- Say $T = 2$, $d_v = 2$, $a_i = [0.7,\ 0.3]$, and for simplicity $v_j = x_j$:

$$
\Large A_i = 0.7\,\underbrace{[1,\ 2]}_{x_1} + 0.3\,\underbrace{[3,\ 4]}_{x_2} = [1.6,\ 2.6]
$$
- So in the $\Large \Sigma$ part of the eqn we are doing scalar vector multiplication only.

<div style="text-align: center;">
<img src="../assets/img/trf5.png"  width="500">
</div>
#### Multi-head Attention:
1. One attention gives one view of how words relate, multiple-attention head gives several views at once. 
2. Analogy: Think of it as several experts reads the same sentence, and then combining their notes.

$$
\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\,W_O
$$

<div style="text-align: center;">
<img src="../assets/img/trf6.png" width="500">
</div>
in the image its being shown that $QKV$ are being sent through the linear layer, but its just the original $QKV$ vectors split in $\Large n_{head}$ number of head. Here is an example:

Take $B=2$, $T_q=5$, $d_{model}=512$, $H=8$, so $d_k = 512/8 = 64$.

|Step|Shape|Example|
|---|---|---|
|Original `q`|$(B,\ T_q,\ d_{model})$|$(2, 5, 512)$|
|After `.view(...)`|$(B,\ T_q,\ H,\ d_k)$|$(2, 5, 8, 64)$|
|After `.transpose(1, 2)`|$(B,\ H,\ T_q,\ d_k)$|$(2, 8, 5, 64)$|

- **`view`** cuts each word's 512 numbers into **8 chunks of 64**, one per head. The total number of values stays the same.
- **`transpose(1, 2)`** swaps $T_q$ and $H$, so each head gets its own $T_q \times d_k$ matrix.

#### Masked Attention:

The Transformer decoder is **auto-regressive**: it predicts the next token using the tokens that come before it.> If a token can **attend to** future tokens, their information leaks into its representation, and the model can simply copy the answer, during training instead of learning to predict it. So, a mask matrix with $-\infty$ **above the diagonal** (and 0 elsewhere) is **added** to $\frac{QK^\top}{\sqrt{d_k}}$ before applying softmax. As a result, the upper-triangular part of the final attention matrix (above the diagonal) becomes zero.
<div style="text-align: center;">
<img src="../assets/img/trf7.png">
</div>


#### Summary

1. There are two versions of self-attention to understand:
   1. **Simplified self-attention** (no trainable weights): take dot products between word embeddings, apply softmax, then take a weighted sum of the embeddings.
      $$A = \text{softmax}(XX^\top)\,X$$
   2. **Transformer self-attention** (Vaswani et al.): adds learned projections for $Q$, $K$, $V$ and scales the scores by $\sqrt{d_k}$.
      $$Q = XW_Q, \quad K = XW_K, \quad V = XW_V$$
      $$\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

2. Take the sentence "The cat sat because it was tired", focusing on the word "it":
<div style="text-align: center;">
	<img src="../assets/img/trf8.png", width="400">
</div>

   - **$Q$ (what am I looking for?):** the query from "it", intuitively "which word do I refer to?"
   - **$K$ (what do I have?):** one key vector for **every** word, describing what it offers for matching.
   - **$V$ (what do I give you?):** one value vector for **every** word, holding the content it passes on.
   - The output for "it" is a weighted mix of all the value vectors, ideally with a high weight on "cat".

3. $Q$ and $K$ decide **whom** to listen to; $V$ is **what** you hear.

4. **Why divide by $\sqrt{d_k}$?** A dot product adds up $d_k$ terms, so its spread grows with dimension (standard deviation $\sqrt{d_k}$, assuming independent entries with mean 0 and variance 1). Large score gaps make softmax give almost all the weight to one word, which makes gradients very small. Scaling prevents this.

5. **Multi-head attention (MHA):**
   - Project $X$ into $Q$, $K$, $V$.
   - Split the last dimension across $h$ heads, so each head gets $d_k = d_{model}/h$. For example, $512/8 = 64$.
   - Each head **independently** computes its attention weights and the weighted sum of its $V$.
   - **Concatenate** the head outputs back to $d_{model}$.
   - Pass the result through a final linear layer $W^O$.
  


## Time Complexity

In a self-attention there are QK matrix dot product which is a $(n \times d)(d \times n) \rightarrow n \times n$.
If $n$ = seq length, then self-attention is calculated for each of the words, total $n^2$ combinations.
and for each dot product there are total $d$ multiplications. $d$ here is the length of vector.

so the final time complexity becomes $O(n^2 d)$.

Sequential operations self-attention takes $O(1)$, because all the words are processed in the same time. Contrary to RNN, where 5-th word need to wait for 1st 4 words to be processed. So for RNN its $O(n)$.


