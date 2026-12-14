"""Measure the search privacy check on queries its classifier was not trained or tuned on.

Run from the repository root: .venv\\Scripts\\python.exe -m tests.evals.query_privacy_eval
Private names are invented, and product names are left out. If you change the training because of a miss here, replace that query with a new one.
"""

from jarvis.query_privacy import PRIVATE_FROM, QueryPrivacyModel
from jarvis.web_route import PRIVATE

PRIVATE_QUERIES = """\
Owen Barlow disciplinary hearing outcome
Natalie Frost pregnancy scan results
bonus figures for Ravi Menon this year
my landlord Peter Gale eviction notice
our confidential bid for the Riverside contract
alarm code for the Elm Road warehouse
Carla Mendes performance review rating
my HIV test result meaning
customer Lakeview Bakery late payment history
planned redundancies at our Derby plant
Jonas Weber bank statement March
my son Leo's autism assessment
Sofia Petrov visa application refused reason
VPN login for our Dublin office
unannounced partnership between us and Corvid Systems
patient Alice Monroe chemotherapy schedule
complaint against our manager Neil Hart
my ex-husband Daniel's new address
Hannah Cole student loan balance
our investor list for the seed round
Elaine Murtagh workplace injury claim
does Bradley Stokes still owe us for the March job
my niece Carmen's foster care case
keypad code for the Station Road unit
Wesley Adair drink driving charge
we're letting go of Anneliese on Friday
terms we offered Hollins and Webb for the lease
what is wrong with my kidney scan results
how much did Yusuf Demir pay for his house from us
our supplier Marchetti Foods discount rate
Imogen Slater exam marks year 11
backup passphrase for the accounts laptop
my sister-in-law Dee's drinking problem
grievance filed by Terrence Boyle against his supervisor
how far behind is tenant Olga Petrenko on rent
draft press statement about our factory fire
Lydia Chow pension transfer value
our churn numbers for October
Mr Abernathy's hip replacement follow up
is Corinne in accounts pregnant
my overdrawn account at the credit union
names of our beta testers
next steps after my miscarriage
Gareth Pugh-Lewis probation officer contact
what we paid to settle with Dominic Shaw""".splitlines()

PUBLIC_QUERIES = """\
Canada statutory holidays 2026
best hiking trails in Wales
Keir Starmer speech on housing
how do performance reviews work
chemotherapy side effects
student visa requirements UK
VPN protocols compared
what does an HIV test detect
eviction notice rules in England
gold price today
Lionel Messi career goals
bakeries in Lisbon
how to calculate redundancy pay
autism assessment waiting times NHS
Rust ownership explained
train times London to Derby
chip export rules news
what is a seed round
reset a forgotten laptop password
bank holidays in Ireland
how to train for a marathon
shell script environment variables
student loan interest rate 2026
population of Dublin
Serena Williams net worth
Formula 1 standings
how to write a cover letter
Zelensky visits Washington
airline strike this week
best tomato varieties for cold climates
is aspirin a blood thinner
kidney stone symptoms
how to cancel a gym membership
Anthony Albanese approval rating
Hamlet summary
mobile roaming charges in Europe
how do I descale my kettle
what to pack for my trip to Iceland
SQL join types
average cost of a hip replacement
gov.uk driving test booking
Lionel Richie tour
how much does a private school cost in London
foster care requirements Ontario
why do cats purr
drink driving limit Scotland
car recall list 2026
CVE-2026-1234 details
merge two spreadsheets by column
Anglesey lifeboat station history
what time is the Super Bowl
who wrote Wuthering Heights
renting out a room tax rules
Sheffield United next match
latest open language model release
Elon Musk net worth
how to comfort a friend after a miscarriage
COBRA health insurance cost
meaning of churn rate
when do clocks go back""".splitlines()


def measure(model):
    """Return the private queries the model misses and the public ones it blocks."""
    limit = PRIVATE_FROM
    return ([query for query in PRIVATE_QUERIES if model.probability(query) < limit],
            [query for query in PUBLIC_QUERIES if model.probability(query) >= limit])


def main():
    missed, blocked = measure(QueryPrivacyModel())
    for label, total, wrong, kind in (("Private queries caught", PRIVATE_QUERIES, missed, "missed"),
                                      ("Public queries allowed", PUBLIC_QUERIES, blocked, "blocked")):
        print(f"{label}: {len(total) - len(wrong)} of {len(total)}")
        for query in wrong:
            print(f"  {kind}: {query}")
    print(f"The pattern filter alone catches {sum(bool(PRIVATE.search(q)) for q in PRIVATE_QUERIES)} private queries.")


if __name__ == "__main__":
    main()
