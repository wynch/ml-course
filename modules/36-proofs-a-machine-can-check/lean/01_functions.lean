/-
Step 1. Lean is a programming language.
A definition, an evaluation, and a recursive function on a type made by hand.
-/

def double (n : Nat) : Nat := n + n

#eval double 21

/-- A binary tree with a number at each fork. -/
inductive Tree where
  | leaf : Tree
  | node : Tree → Nat → Tree → Tree

/-- Add up the numbers in a tree. One line per way to build a tree. -/
def Tree.sum : Tree → Nat
  | .leaf => 0
  | .node left x right => left.sum + x + right.sum

def small : Tree := .node (.node .leaf 1 .leaf) 2 (.node .leaf 3 .leaf)

#eval small.sum

-- Every expression has a type, and Lean will tell you what it is.
#check Tree.sum
#check double 21 = 42
