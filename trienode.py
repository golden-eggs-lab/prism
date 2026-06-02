from typing import Dict, List
import numpy as np

class TrieNode:
    def __init__(self):
        self.children: Dict[int, 'TrieNode'] = {}  # Dictionary to store child nodes
        self.end: bool = False  # Marks the end of a valid value in the trie
        self.value: int = 0  # Stores the value associated with the node (root's value is the count of unique values in the column)

    def insert(self, token_list: List[int]) -> None:
        """
        Inserts a list of tokens into the trie.

        Args:
            token_list (List[int]): The list of token IDs to insert.
        """
        node = self
        node.value += 1
        for token in token_list:
            if token not in node.children:
                node.children[token] = TrieNode()
            node = node.children[token]
            node.value += 1
        node.end = True

    def search(self, token_list: List[int]) -> List[int]:
        """
        Searches for a token sequence in the trie and returns the list of next possible tokens.

        Args:
            token_list (List[int]): The list of token IDs to search for.

        Returns:
            List[int]: A list of possible next token IDs after the given sequence.
        """
        node = self
        for token in token_list:
            if token in node.children:
                node = node.children[token]
            else:
                return []  # Sequence not found
        return list(node.children.keys())

    def num_possible_value(self, token_list: List[int]) -> int:
        """
        Returns the number of possible values given a token sequence.
        If called with an empty token list, returns the total number of unique values for that column.

        Args:
            token_list (List[int]): The list of token IDs to evaluate.

        Returns:
            int: Number of possible values.
        """
        if not token_list:
            return self.value

        node = self
        for token in token_list:
            if token in node.children:
                node = node.children[token]
            else:
                return 0
        return node.value
    
    def get_remaining_tokens(self) -> List[int]:
        """
        Retrieves the remaining tokens from the current node to the end of the sequence.

        Returns:
            List[int]: A list of remaining token IDs.
        """
        tokens = []
        node = self
        while not node.end:
            if len(node.children) != 1:
                # Should not happen if called only when node.value == 1
                raise ValueError("Node has more than one child, expected only one.")
            next_token = next(iter(node.children))
            tokens.append(next_token)
            node = node.children[next_token]
        return tokens
