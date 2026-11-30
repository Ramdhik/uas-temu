"""
MODEL 1 - BOOLEAN RETRIEVAL

Dokumen dianggap cocok atau tidak cocok (tidak ada skor / ranking).
Mendukung operator AND, OR, NOT dan tanda kurung.

Cara kerja:
    1. Bangun inverted index:  term -> kumpulan nomor dokumen yang memuat term itu
    2. Query diubah dari infix ke postfix   ("a AND b" -> "a b AND")
    3. Postfix dihitung dengan operasi himpunan:
           AND = irisan (&),  OR = gabungan (|),  NOT = komplemen
"""

import re

from retrieval.preprocessing import preprocess_text


OPERATORS = {"AND", "OR", "NOT"}

# Angka lebih besar = dikerjakan lebih dulu
PRECEDENCE = {"NOT": 3, "AND": 2, "OR": 1}


class BooleanModel:
    def __init__(self, docs_tokens: list[list[str]]):
        self.all_docs = set(range(len(docs_tokens)))
        self.inverted_index = self._build_inverted_index(docs_tokens)

    def _build_inverted_index(self, docs_tokens: list[list[str]]) -> dict[str, set[int]]:
        inverted_index = {}
        for doc_index, tokens in enumerate(docs_tokens):
            for term in set(tokens):
                inverted_index.setdefault(term, set()).add(doc_index)
        return inverted_index

    # -----------------------------------------------------------------------
    # Pencarian
    # -----------------------------------------------------------------------
    def search(self, query: str) -> list[int]:
        """Mengembalikan nomor dokumen yang memenuhi query, urut dari yang terkecil."""
        tokens = self._split_query(query)
        tokens = self._add_implicit_and(tokens)
        postfix = self._to_postfix(tokens)
        matched_docs = self._evaluate_postfix(postfix)
        return sorted(matched_docs)

    def get_posting(self, word: str) -> set[int]:
        """Kumpulan dokumen yang memuat sebuah kata query."""
        terms = preprocess_text(word)
        if not terms:  # kata habis terbuang (misalnya stopword)
            return set()

        # Jika satu kata menghasilkan beberapa term, dokumen harus memuat semuanya
        posting = set(self.all_docs)
        for term in terms:
            posting &= self.inverted_index.get(term, set())
        return posting

    # -----------------------------------------------------------------------
    # Langkah 1: pecah query menjadi operator, tanda kurung, dan kata
    # -----------------------------------------------------------------------
    def _split_query(self, query: str) -> list[str]:
        raw_tokens = re.findall(r"\(|\)|[^\s()]+", query)

        tokens = []
        for token in raw_tokens:
            if token.upper() in OPERATORS:
                tokens.append(token.upper())
            else:
                tokens.append(token)
        return tokens

    # -----------------------------------------------------------------------
    # Langkah 2: "robot alien" dianggap "robot AND alien"
    # -----------------------------------------------------------------------
    def _add_implicit_and(self, tokens: list[str]) -> list[str]:
        result = []
        for token in tokens:
            if result:
                previous = result[-1]
                previous_ends_operand = previous not in OPERATORS and previous != "("
                current_starts_operand = token not in {"AND", "OR", ")"}
                if previous_ends_operand and current_starts_operand:
                    result.append("AND")
            result.append(token)
        return result

    # -----------------------------------------------------------------------
    # Langkah 3: infix -> postfix (algoritma shunting-yard)
    # -----------------------------------------------------------------------
    def _to_postfix(self, tokens: list[str]) -> list[str]:
        output = []
        stack = []

        for token in tokens:
            if token == "(":
                stack.append(token)

            elif token == ")":
                while stack and stack[-1] != "(":
                    output.append(stack.pop())
                if stack:
                    stack.pop()  # buang "("

            elif token in OPERATORS:
                while stack and stack[-1] != "(" and self._should_pop(stack[-1], token):
                    output.append(stack.pop())
                stack.append(token)

            else:  # kata biasa
                output.append(token)

        while stack:
            operator = stack.pop()
            if operator != "(":
                output.append(operator)

        return output

    def _should_pop(self, operator_on_stack: str, new_operator: str) -> bool:
        # NOT hanya punya satu operand di kanannya, jadi "NOT NOT a" tidak boleh di-pop dulu
        if new_operator == "NOT":
            return PRECEDENCE[operator_on_stack] > PRECEDENCE[new_operator]
        return PRECEDENCE[operator_on_stack] >= PRECEDENCE[new_operator]

    # -----------------------------------------------------------------------
    # Langkah 4: hitung postfix dengan operasi himpunan
    # -----------------------------------------------------------------------
    def _evaluate_postfix(self, postfix: list[str]) -> set[int]:
        stack = []

        for token in postfix:
            if token == "NOT":
                operand = stack.pop() if stack else set()
                stack.append(self.all_docs - operand)

            elif token == "AND":
                right = stack.pop() if stack else set()
                left = stack.pop() if stack else set()
                stack.append(left & right)

            elif token == "OR":
                right = stack.pop() if stack else set()
                left = stack.pop() if stack else set()
                stack.append(left | right)

            else:
                stack.append(self.get_posting(token))

        return stack.pop() if stack else set()
