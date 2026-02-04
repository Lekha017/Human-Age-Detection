def get_age_group(age):
    if age <= 5:
        return 0  # Baby
    elif age <= 18:
        return 1  # Teen
    elif age <= 50:
        return 2  # Adult
    else:
        return 3  # Old

AGE_GROUP_LABELS = ["Baby", "Teen", "Adult", "Old"]
