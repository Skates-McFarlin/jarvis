"""Measure the main model's small decisions on labelled examples, against a model server that is already running.

The cutoffs in jarvis/decisions.py come from CALIBRATION. HELD_OUT was not used to choose them. All names are invented.

    .venv\\Scripts\\python.exe -m tests.evals.decisions_eval
"""

import time
from pathlib import Path
from statistics import median

from jarvis import decisions as subject
from jarvis.config import Config
from jarvis.runtime import make_runtime


ROOT = Path(__file__).resolve().parents[2]

# For each decision: (examples that should say yes, examples that should say no).
CALIBRATION = {
    "deep": ((
        "Three friends split a bill where one had no drinks and another left early, so work out what each of them owes",
        "I can plant two of four crops on three fields and some ruin the soil for others, so which order earns most over three years",
        "Prove that there is no largest prime number and point out where the argument would fail for even numbers",
        "A train leaves at nine at 80 km an hour and a faster one follows at ten, so when and where do they meet if the second stops for twelve minutes",
        "Compare renting for six years with buying now if prices rise two percent, rates fall next year and I may move after four",
        "Here are five witness statements that cannot all be true, so find out which one person must be lying",
        "Design a seating plan for twelve guests where four pairs must be apart and two people need to be near the door",
        "Our queue grows every Monday even though staffing is the same, so reason through the possible causes and how to tell them apart",
        "Find the smallest number of weighings needed to find one heavier coin among twelve and explain why fewer cannot work",
        "Should we fix the old boiler or replace it, given the repair odds, the fuel saving and a grant that ends in March",
    ), (
        "Could you write a cheerful two line note for the team saying that the cake is in the kitchen",
        "What is a good way to keep basil fresh for a few days once I have brought it home",
        "Please give me four names for a small bakery that sells mostly bread and is close to the sea",
        "Tell me in one or two sentences what a lighthouse keeper used to do all day long",
        "I finally finished painting the spare room today and I am so happy with how it looks",
        "Can you make this shorter: we are writing to let you know that the meeting has been moved to Tuesday",
        "What does the phrase break the ice mean and can you use it in a simple sentence for me",
        "Remind me how many grams there are in an ounce, I always forget it when I am baking",
        "Write a short and friendly reply saying that I can come on Saturday but not until after lunch",
        "Which is the bigger animal, a blue whale or an elephant, and roughly how much does each one weigh",
    )),
    "documents": ((
        "What notice period does our tenancy agreement give if we want to leave early?",
        "Who was named as the backup contact in the Fernhill project plan?",
        "How much did the kitchen quote say the worktops would cost?",
        "What did we agree about overtime in the March team meeting?",
        "Which paint colours are listed in my notes for the hallway?",
        "What does the travel policy say about booking first class trains?",
        "When is the second payment due according to the Larkspur contract?",
        "What temperature does the manual I saved recommend for the freezer?",
        "How many volunteers did last year's event report say we needed?",
        "What reasons did the audit report give for the late invoices?",
    ), (
        "What is the usual notice period for leaving a rented flat in England?",
        "How do I choose a paint colour that makes a hallway look brighter?",
        "Why do trains make a clicking sound on some tracks and not others?",
        "What should a good project plan for a small team normally include?",
        "Can you suggest a polite way to ask a colleague to be quieter?",
        "What temperature should a home freezer normally be kept at?",
        "How do people usually thank volunteers after a community event?",
        "What is the difference between an invoice and a receipt, please?",
        "Can you write a short poem about a kitchen on a rainy morning?",
        "Is it better to water tomato plants in the morning or the evening?",
    )),
    "conflict": ((
        ("Works from home on Fridays.", "Is in the office every Friday."),
        ("The shop opens at 8 am.", "The shop opens at 10 am."),
        ("Has two children.", "Has no children."),
        ("Prefers short replies.", "Wants long, detailed replies."),
        ("The project is called Fernhill.", "The project is now called Larkspur."),
        ("Does not eat fish.", "Eats salmon for lunch most days."),
        ("Lives alone.", "Lives with a partner and their son."),
        ("The budget is 5,000 pounds.", "The budget is 12,000 pounds."),
        ("Uses a laptop without a mouse.", "Always uses a mouse with the laptop."),
        ("Speaks no French.", "Is fluent in French."),
    ), (
        ("Works from home on Fridays.", "Finishes work at 4 pm."),
        ("The shop opens at 8 am.", "The shop closes at 6 pm."),
        ("Has two children.", "The older child is called Wren."),
        ("Prefers short replies.", "Prefers replies in plain English."),
        ("The project is called Fernhill.", "Fernhill is a garden redesign."),
        ("Does not eat fish.", "Enjoys mushroom soup."),
        ("Lives alone.", "Lives near the river."),
        ("The budget is 5,000 pounds.", "The budget was approved by Odette."),
        ("Uses a laptop without a mouse.", "Uses two screens at work."),
        ("Speaks no French.", "Is planning a trip to Lyon."),
        ("Plays the cello.", "Plays the piano."),
        ("Has a cat called Pip.", "Has a dog called Moss."),
        ("Likes tea.", "Likes coffee."),
        ("Is learning Spanish.", "Is learning to swim."),
        ("The office is in Leeds.", "The warehouse is in Hull."),
    )),
}
HELD_OUT = {
    "deep": ((
        "Two taps fill a bath at different speeds and the plug leaks, so how long until it is full if one tap stops after five minutes",
        "Work out which of these three phone plans is cheapest if I use more data in summer and travel abroad twice a year",
        "Five people each own a different pet and drink, and here are eight clues, so who owns the fish",
        "Explain whether a fair coin landing heads ten times changes the odds of the next throw and prove your answer",
        "We can hire two people now or three in six months, so weigh up the cost, the delay and the risk of losing the client",
        "Find the mistake in this reasoning: all roses fade, this flower fades, so this flower must be a rose and needs the same care",
        "Plan the shortest route that visits six towns once, given these distances, and show that no other order is better",
        "Sales fell while visits rose and prices stayed the same, so work through what could explain it and what would rule each cause out",
    ), (
        "Give me a nice caption for a photo of my dog asleep on a pile of clean washing",
        "What is the name for a group of owls, and is there a different word for crows",
        "Can you tell me what the word serendipity means without using any difficult words at all please",
        "Please rewrite this so that it sounds warmer: your order has been sent and will arrive on Thursday",
        "I had the best walk along the coast this morning and saw two seals close to the beach",
        "What is an easy starter that I can make ahead for six people who do not eat meat",
        "Write a short message to my landlord to say that the kitchen light has stopped working again",
        "How long does it usually take to boil an egg so that the middle is still a little soft",
        "Suggest three quiet indoor hobbies for someone who likes making things but has very little space",
        "Who wrote the play about the two young lovers from families that hate each other in Verona",
    )),
    "documents": ((
        "What discount did we promise Odette in the renewal letter?",
        "Which rooms does the survey report say have damp in them?",
        "How long does our returns policy give people to send things back?",
        "What were the action points from the Larkspur kick-off notes?",
        "Who does the fire plan say should check the top floor?",
        "What serial number did I write down for the old washing machine?",
        "How many sick days does the staff handbook allow without a note?",
        "What did the vet's letter say about changing the cat's food?",
    ), (
        "What usually causes damp in the rooms of an older house?",
        "How do shops normally decide how long their returns policy should be?",
        "What is a fun opening activity for the first meeting of a project?",
        "How often should smoke alarms be tested in an ordinary home?",
        "Why do washing machines shake so much during the last spin?",
        "Can you explain what a staff handbook is to a new manager?",
        "What foods are dangerous for cats even in very small amounts?",
        "Can you help me word a kind letter to an old friend?",
        "What is the best way to take notes in a long meeting?",
        "How many sick days do people take in a year on average?",
    )),
    "conflict": ((
        ("Gets up at 5 am.", "Never gets up before 9 am."),
        ("The launch is in April.", "The launch is in September."),
        ("Owns a house.", "Rents a flat and has never owned a home."),
        ("Wants replies in English.", "Wants every reply in Welsh."),
        ("The team lead is Wren.", "The team lead is Moss."),
        ("Cannot drive.", "Drives to work every day."),
        ("The app is free.", "The app costs 4 pounds a month."),
        ("Is an only child.", "Has two sisters."),
        ("Dislikes phone calls and wants email only.", "Prefers a phone call to an email."),
        ("The office has no parking.", "The office has a car park for forty cars."),
    ), (
        ("Gets up at 5 am.", "Goes running before breakfast."),
        ("The launch is in April.", "The launch event is in Bristol."),
        ("Owns a house.", "The house has a small garden."),
        ("Wants replies in English.", "Wants dates written in full."),
        ("The team lead is Wren.", "Moss joined the team in May."),
        ("Cannot drive.", "Takes the bus to work."),
        ("The app is free.", "The app works offline."),
        ("Is an only child.", "Has three cousins."),
        ("Likes jazz.", "Likes folk music."),
        ("Is allergic to cats.", "Is allergic to pollen."),
        ("Has a bike.", "Has a car."),
        ("Reads the news at breakfast.", "Reads novels at night."),
    )),
}
CUTOFF = {"deep": "DEEP", "documents": "DOCUMENTS", "conflict": "CONFLICT"}


def scores(decisions, data):
    ask = {"deep": decisions.deep, "documents": decisions.documents, "conflict": lambda pair: decisions.conflict(*pair)}
    return {name: tuple([(item, ask[name](item)) for item in group] for group in groups)
            for name, groups in data.items()}


def main():
    config = Config.load(ROOT / "jarvis.toml")
    decisions = subject.Decisions(make_runtime(config, "llama"))
    decisions.deep("Hello")  # The first request includes one-off work.
    for label, data in (("calibration", CALIBRATION), ("held out", HELD_OUT)):
        started, count = time.perf_counter(), 0
        for name, (yes, no) in scores(decisions, data).items():
            cutoff = getattr(subject, CUTOFF[name])
            count += len(yes) + len(no)
            missing = sum(value is None for _, value in yes + no)
            wrong = [(item, value) for item, value in yes if value is not None and value < cutoff]
            wrong += [(item, value) for item, value in no if value is not None and value >= cutoff]
            print(f"{label}, {name}: caught {sum((v or 0) >= cutoff for _, v in yes)} of {len(yes)}, "
                  f"false alarms {sum((v or 0) >= cutoff for _, v in no)} of {len(no)}, no answer {missing}. "
                  f"Lowest yes {min(v or 0 for _, v in yes):.4f}, median {median(v or 0 for _, v in yes):.4f}. "
                  f"Highest noes {[round(v, 4) for v in sorted((v or 0 for _, v in no), reverse=True)[:4]]}")
            for item, value in wrong:
                print(f"    {value:.4f} {item}")
        print(f"{label}: {(time.perf_counter() - started) / count * 1000:.0f} ms per decision")


if __name__ == "__main__":
    main()
