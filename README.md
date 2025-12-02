# IRBinDiff: Binary Code Similarity Detection via Graph Contrastive Learning on Intermediate Representations

## 1. Experimental Environment

Our experimental environment is amachine running on Ubuntu 20.04 OS, equipped with 10 * NVIDIA GeForce RTX 3090 GPU and a 48-core Intel Xeon Gold 5220R CPU.
We use Python 3.8 with PyTorch 1.11.0, Cuda 11.3, dgl, gensim, OmegaConf, Docker.

## 2. Workflow

1. First, decompile the binary file to LLVM-IR form. Then extract LLVM-IR into a `.json` file for preprocessing and instruction normalization
2. Then use BERT pre-training to generate the basic block embedding of the function
3. Use GGNN for contrastive learning to generate the final function embedding
4. Finally, Use Cosine similarity for comparison during inference

![](overview.jpg)

## 3. Directory Structure

The key directories in this repository are:

- `conf/`: Contains the .yml file storing the GGNN training parameters
- `dataset/`: Contains all datasets (Due to file size restrictions, we will make the entire dataset public on Google-Drive after the paper is accepted.)
  - `bert/`: Contains corpus and vocabulary related to BERT pre-training
  - `test/`: Contains test dataset related
  - `train/`: Contains train dataset related
- `model/`: Contains GGNN training related scripts
- `src/`: 
  - `BERT/`: Contains BERT pre-training related scripts
  - `datautil/`: Contains scripts for various utils
  - `Record/`: Save the checkpoints of the GGNN training model

## 4. Training Process

1. Decompile with Retdec to lift the binary to LLVM-IR `.ll` file.
    Path:  `/src/datautil/Bin2RetdecLL.bash`
    ```bash
    bash Bin2RetdecLL.bash
    ```
2. Extract LLVM-IR files into `.json` format (complete function boundary division, control flow graph extraction, instruction simplification).
    Path:  `/src/datautil/RetdecLL2Functions.py`
    ```python
    python RetdecLL2Functions.py
    ```
3. Perform instruction tokenization and normalization.
    Path:  `/src/datautil/instruction_normalization.py`
    ```python
    python instruction_normalization.py
    ```
4. Generate BERT pre-trained corpus and perform corpus preprocessing.
    Path:  `/src/BERT/generate_corpus.py`
    ```python
    python generate_corpus.py
    python generate_preprocessed_corpus.py
    ```
5. Generate BERT pre-trained vocabulary. Path:  `/src/BERT/generate_vocab.py`
    ```python
    python generate_vocab.py
    ```
6. Pre-training BERT. Path:  `/src/BERT/train_BERT.py`
    ```python
    python train_BERT.py
    ```
7. Load the pre-trained BERT and generate basic block-level embeddings. Path:  `/src/BERT/generate_embedded_dataset.py`
    ```python
    python generate_embedded_dataset.py
    ```
8. Perform GGNN training. Path:  `/src/train.py`
    ```python
    python train.py  dataset.train_json_path ="../dataset/train/embedded/train.func.normalized.blockembedded.dw.128d.json"
    ```

## 5. Model Inference

1. Generate the ground true of test set, which is a `.json` file divided into groups. Path: `/src/datautil/generate_csv_withinfo.py`
    ```python
    python generate_csv_withinfo.py
    ```
2. Generate the question set for each task, i.e. XA, XO, etc. Path: `/src/datautil/generate_test_question_task.py`
    ```python
    python generate_test_question_task.py
    ```
3. Generate test results for each question set. Path: `/src/test.py`
    ```python
    python test.py
    ```
4. Calculation metrics. Path: `/src/experiments/onetoone.py`
    ```python
    python onetoone.py
    python onetomany.py
    ```

## Others

The binary dataset (big volume) will be released on Google-Drive soon ...


