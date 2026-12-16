from typing import List


class Solution:
    def get_merges(self, corpus: str, num_merges: int) -> List[List[str]]:
        # 1. Split corpus into a list of individual characters
        # 2. For each merge step:
        #    a. Count frequency of all adjacent token pairs
        #    b. Find the most frequent pair (break ties lexicographically)
        #    c. Merge all non-overlapping occurrences left to right
        #    d. Record the merge as [token_a, token_b]
        # 3. Return the list of merges performed
        tokens = list(corpus)
        res = []

        if len(tokens) == 1: 
            return [[corpus]]
        for _ in range(num_merges):
            freq = {}
            best_pair = (float('-inf'), (tokens[0], tokens[1]))
            for i, t in enumerate(tokens): 
                if i == len(tokens)-1:
                    continue
                freq[(t, tokens[i+1])] = freq.get((t, tokens[i+1]), 0) + 1
                best_pair = best_pair = min(best_pair,(freq[(t, tokens[i+1])], (t, tokens[i+1])),key=lambda x: (-x[0], x[1]))

            res.append(list(best_pair[1]))
            tmp = []
            removed = False
            for i, t in enumerate(tokens): 
                if i == len(tokens)-1:
                    tmp.append(t)
                    continue
                if removed:
                    removed = False
                    continue
                if (t, tokens[i+1]) == best_pair[1]:
                    tmp.append("".join(best_pair[1]))
                    removed = True
                    continue

                tmp.append(t)
            print(tmp)
            tokens = tmp   

        return res