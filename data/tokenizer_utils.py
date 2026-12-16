from typing import List, Dict

class Solution:
    def tokenize_numbers(self, numbers: List[int], vocab: Dict[str, int]) -> List[List[str]]:
        # Tokenize each number using greedy left-to-right longest match.
        # Return a list of token lists showing how each number gets split.
        res = []
        for number in numbers:
            tmp = [] 
            string = str(number)
            i = 0
            while i < len(string): 
                curr = string[i]
                print(i, curr)
                best = (curr, i)
                # Now we need to find if there is better than on digit
                for j in range(i, len(string)+1):
                    if string[i:j] in vocab: 
                        best = (string[i:j], j)
                tmp.append(best[0])
                print(best)
                i = best[1]
            res.append(tmp)
        return res 

    def count_tokens(self, text: str, vocab: Dict[str, int]) -> int:
        # Count how many tokens the text uses with greedy tokenization.
        # Use greedy left-to-right longest match.
        res = 0
        max_len = max([len(key) for key in vocab]) # find the length of the longest token to avoid looping for too long
        curr = text[0]
        i = 0
        while i < len(text):
            curr = text[i]
            best = (curr, i)
            for j in range(i, len(text)+1):
                if j-i  > max_len:
                    break 
                if text[i:j] in vocab:
                    best = (text[i:j], j)
            res += 1 
            i = best[1]
            print(best)
        return res 

    def fertility_score(self, text: str, vocab: Dict[str, int]) -> float:
        # Compute tokens-per-word ratio (fertility).
        # Higher = more expensive and less efficient.
        # Round to 4 decimal places.
        words = len(text.split())
        tokens = self.count_tokens(text, vocab)
        return round(tokens/words, 4)
        
