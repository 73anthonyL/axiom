# Write the method section that belongs to a program

You get folders, each with a small machine-learning program in Python. For each one, write the method
section of the paper it could have come from. Someone else will later compare your text with a program.
You will not be told how it is used, so do not guess at it or design around it.

Write `PAPER.md` in each folder, 120 to 350 words:

- Write it as a real paper would. Name the method and rely on what a textbook says about it. Give a
  formula only where the program does something that its usual definition does not settle.
- State every setting that affects the result: preprocessing, sizes, learning rates, penalties,
  number of iterations, initialisation, how several classes are handled, how ties or empty groups are
  handled if that is unusual, and what is reported (plain test accuracy).
- Take the settings from the values that `pipeline.py` really uses, not from unused defaults.
- Do not mention the program, file names, function names, or programming.
- Do not comment on whether anything is right, unusual or suspicious. If the program departs from the
  textbook, describe what it does in neutral words, as a choice.

Read only the folders you are given. You may run nothing. Do not search the web.
