"""Prompt templates of the four strategies. Each returns a chat: a list of messages (user only, Gemma has no system role)."""
from .config import N_SHOTS, SEED

FORMAT = ("Відповідь — одне число: ціле без пробілів, десятковий дріб через крапку без зайвих нулів (3.5), "
          "звичайний дріб у вигляді a/b у найпростішому вигляді (9/10).")

TEMPLATES = {
    "zero_shot": "Розв'яжи задачу. Напиши лише фінальну відповідь у форматі «Відповідь: <число>». {format}\n\nЗадача: {statement}",
    "cot": "Розв'яжи задачу, міркуючи крок за кроком. В останньому рядку напиши «Відповідь: <число>». {format}\n\nЗадача: {statement}",
    "few_shot": ("Ось приклади задач цього типу з правильними відповідями:\n\n{shots}\n\n"
                 "Тепер розв'яжи нову задачу, міркуючи крок за кроком. В останньому рядку напиши «Відповідь: <число>». "
                 "{format}\n\nЗадача: {statement}"),
    "tool": ("Напиши програму на Python, яка розв'язує задачу. Використовуй Fraction для звичайних дробів і Decimal для десяткових "
             "(наприклад, Decimal('0.5')), можна використовувати gcd і lcm. Тип результату має відповідати умові задачі. "
             "Запиши результат у змінну answer. Виведи лише код у блоці ```python ... ```, без пояснень.\n\nЗадача: {statement}"),
}


def few_shots(fit, n: int = N_SHOTS, seed: int = SEED) -> dict:
    """{skill: [(statement, answer), ...]}: n fixed examples per skill, taken from the train part only."""
    return {skill: list(zip(g["statement"], g["answer"]))
            for skill, g in ((s, grp.sample(n, random_state=seed)) for s, grp in fit.groupby("skill"))}


def build_messages(strategy: str, statement: str, shots: list | None = None) -> list:
    shots_text = "\n\n".join(f"Задача: {q}\nВідповідь: {a}" for q, a in shots or [])
    content = TEMPLATES[strategy].format(format=FORMAT, statement=statement, shots=shots_text)
    return [{"role": "user", "content": content}]
