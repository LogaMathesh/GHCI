"""Fixed first-name list for the rename_person control.

Split into two groups so a swap keeps the question's pronouns correct.
Left out on purpose: names that are also ordinary words, months or places
(May, Will, Mark, Penny, Jordan) and names ending in "s", whose possessive
(James') would not survive a swap.
"""

FEMALE = (
    "Alice", "Amanda", "Amy", "Angela", "Anna", "Ashley", "Barbara", "Bella", "Betty", "Carla",
    "Carol", "Chloe", "Claire", "Diana", "Donna", "Dorothy", "Elena", "Eliza", "Ella", "Emily",
    "Emma", "Eva", "Gloria", "Hannah", "Helen", "Isabella", "Janet", "Jasmine", "Jennifer", "Jessica",
    "Julia", "Karen", "Kate", "Kim", "Laura", "Linda", "Lisa", "Lucy", "Maria", "Marie", "Martha",
    "Mary", "Megan", "Melanie", "Mia", "Monica", "Nancy", "Natalie", "Nina", "Olivia", "Rachel", "Rebecca", "Samantha",
    "Sandra", "Sara", "Sarah", "Sophia", "Susan", "Tina", "Wendi", "Wendy", "Zoe",
)

MALE = (
    "Aaron", "Adam", "Alan", "Albert", "Alex", "Andrew", "Anthony", "Arthur", "Ben", "Billy", "Brandon",
    "Brian", "Carl", "Daniel", "David", "Edward", "Eric", "Ethan", "George", "Henry", "Ian",
    "Jack", "Jacob", "Jake", "Jason", "Jeff", "Jeremy", "Jim", "Joe", "John", "Jonathan",
    "Joseph", "Josh", "Kevin", "Kyle", "Larry", "Leo", "Liam", "Luke", "Matthew", "Michael",
    "Nathan", "Noah", "Oliver", "Oscar", "Patrick", "Paul", "Peter", "Rafael", "Raymond", "Richard", "Robert", "Ryan",
    "Sam", "Samuel", "Sean", "Stephen", "Steven", "Tim", "Tom", "Tyler", "William",
)

GROUPS = (FEMALE, MALE)
