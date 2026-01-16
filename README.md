# Semantic Similarity with a Custom Transformer Encoder

This project implements an **encoder-only Transformer from scratch** inspired by  
*“Attention Is All You Need”* and applies it to a **semantic similarity task** using sentence embeddings.

---

## Overview

Given two sentences, the system outputs a **cosine similarity score** indicating their semantic closeness.

---

## Repository Structure

- `e_transformer.py`  
  Encoder-only Transformer implemented from first principles:
  self-attention, multi-head attention, positional encoding, feed-forward layers, and layer normalization.

- `model.py`  
  Builds a sentence encoder on top of the custom Transformer using **mean pooling** and
  trains it with **CosineEmbeddingLoss**.

- `engine.py`  
  Runs inference by generating sentence embeddings and computing cosine similarity.

---

## Model Details

- Architecture: Encoder-only Transformer  
- Sentence embedding: Mean pooling over token embeddings  
- Similarity metric: Cosine similarity  

---

## Training

- Trained on sentence-pair similarity data (Quora-style duplicates)
- Objective: learn an embedding space where similar sentences are closer than dissimilar ones

---

## Model Weights

Trained weights are not included due to GitHub file size limits.  
Available on request.

---

## Motivation

Built as a learning-focused project to understand the Transformer architecture
and apply it to a real NLP task.
