import torch
from typing import Tuple
from torch.utils.data import DataLoader
import numpy as np
import os
from .PCFG import PCFG
import pickle as pkl

def get_dataloader(
        language: str = 'english', # in ['english', 'expr', 'dyck']
        config: dict = {'n_nouns': 10,
                        'n_verbs': 10,
                        'n_adjectives': 10,
                        'n_pronouns': 10,
                        'n_adverbs': 10,
                        'n_conjunctions': 2,
                        'p_conjunctions': 0.15,
                        'n_prepositions': 0,
                        'relative_clauses': False,
                        'transitive_verbs': False
                        },
        alpha: float = 1e5,
        prior_type: str = 'dirichlet',
        num_iters: int = 1e6,
        max_sample_length: int = 128,
        seed: int = 42,
        batch_size: int = 32,
        num_workers: int = 4,
        ):
    """Define the PCFG dataloader.

    Args:
        language: The language of the PCFG. One of ['english', 'expr', 'dyck'].
        config: The configuration of the PCFG.
        alpha (float): Concentration parameter for Dirichlet prior. Default 1e5 (near-uniform).
        prior_type (str): Type of prior. Default 'dirichlet'.
        num_iters (int): Number of samples per epoch.
        max_sample_length (int): Maximum padded sequence length.
        seed (int): Random seed.
        batch_size (int): Batch size.
        num_workers (int): DataLoader worker processes.

    Returns:
        DataLoader: A PyTorch-compatible PCFG dataloader.
    """

    dataset = PCFGDataset(
            language=language,
            config=config,
            alpha=alpha,
            prior_type=prior_type,
            num_iters=num_iters,
            max_sample_length=max_sample_length,
            seed=seed,
        )

    dataloader = DataLoader(
                dataset,
                sampler=torch.utils.data.RandomSampler(dataset, replacement=True),
                shuffle=False,
                pin_memory=True,
                batch_size=batch_size,
                num_workers=num_workers,
            )

    return dataloader



class PCFGDataset():
    def __init__(self,
        language: str = 'english',
        config: dict = {'n_nouns': 10,
                        'n_verbs': 10,
                        'n_adjectives': 10,
                        'n_pronouns': 10,
                        'n_adverbs': 10,
                        'n_conjunctions': 2,
                        'p_conjunctions': 0.15,
                        'n_prepositions': 0,
                        'relative_clauses': False,
                        'transitive_verbs': False},
        alpha: float = 1e5,
        prior_type: str = 'dirichlet',
        num_iters: int = 1e6,
        max_sample_length: int = 128,
        seed: int = 42,
        ):
        """Define the PCFG dataset."""

        self.num_iters = int(num_iters)
        self.max_sample_length = max_sample_length

        # Task definitions (free generation only)
        self.tasks_dict = {}
        for n_task, task in enumerate(['freegen']):
            self.tasks_dict[f'Task{n_task}'] = task
        self.task_tokens = list(self.tasks_dict.keys())
        self.prior_over_tasks = [1.0]

        # Define the PCFG
        self.PCFG = PCFG(
            language=language,
            config=config,
            alpha=alpha,
            prior_type=prior_type,
            seed=seed,
            tasks=self.tasks_dict,
        )

        # Instruction decorator: "Task: Task0 \n Ops: <null> \n Out:"
        self.instruction_decorator = 'Task: {task_token} \n Ops: {ops} \n Out:'
        self.decorator_length = len(self.PCFG.tokenize_sentence(
            self.instruction_decorator.format(task_token='Task0', ops='<null>')
        ))

        # Special tokens
        self.pad_token = '<pad>'
        self.pad_token_id = self.PCFG.vocab['<pad>']

        # Task token indices
        self.task_token_idx = {t: self.PCFG.tokenize_sentence(t)[0] for t in self.task_tokens}

        # PCFG sentence generator (infinite iterator)
        self.generator = self.PCFG.sentence_generator(num_of_samples=self.num_iters)

        # Input template for generation (used in inference/evals)
        self.template = torch.tensor(self.PCFG.tokenize_sentence('Task: Task0 \n Ops: <null> \n Out:'))


    def save_grammar(self, path_to_results: str):
        """Save the grammar underlying the dataset."""
        base_dir = os.path.join(path_to_results, 'grammar')
        os.makedirs(base_dir, exist_ok=True)
        with open(os.path.join(base_dir, 'PCFG.pkl'), 'wb') as f:
            pkl.dump(self.PCFG, f)


    def load_grammar(self, path_to_results: str):
        """Load and override grammar of the dataset."""
        base_dir = os.path.join(path_to_results, 'grammar')
        with open(os.path.join(base_dir, 'PCFG.pkl'), 'rb') as f:
            self.PCFG = pkl.load(f)


    def __len__(self):
        return self.num_iters


    def __getitem__(self, index):
        """Get the next padded, decorated sequence from the PCFG generator."""

        while True:
            # Generate next sentence
            sequence = self.generator.__next__()

            # Tokenize
            sequence = torch.tensor(self.PCFG.tokenize_sentence(sequence))
            seq_length = float(sequence.size(0))

            # Build instruction prefix
            task_token = np.random.choice(self.task_tokens, p=self.prior_over_tasks)
            if task_token == 'Task0':
                ops = '<null>'
            else:
                raise ValueError(f"Invalid task token: {task_token}")
            instr = torch.tensor(self.PCFG.tokenize_sentence(
                self.instruction_decorator.format(task_token=task_token, ops=ops)
            ))

            # Prepend decorator and append <eos>
            sequence = torch.cat((
                instr,
                sequence,
                torch.tensor([self.PCFG.vocab['<eos>']])
            ))

            # Accept only sequences that fit within max_sample_length (with buffer)
            if sequence.size(0) > self.max_sample_length - 10:
                pass  # Retry — sentence too long
            else:
                # Pad to max_sample_length
                sequence = torch.cat((
                    sequence,
                    torch.tensor([self.pad_token_id] * (self.max_sample_length - len(sequence)))
                ))
                break

        return sequence, seq_length
