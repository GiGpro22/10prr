# маскировка персональных данных (из лекции, чуть поправил)


def mask_phone(phone):
    # +79991234567 -> +799***4567
    if phone is None:
        return ""
    phone = str(phone)
    if len(phone) >= 10:
        return phone[:4] + "***" + phone[-4:]
    return phone


def mask_name(name):
    # короткие имена тоже норм обрабатываем (в лекции там баг был)
    if name is None:
        return ""
    name = str(name)
    n = len(name)
    if n == 0:
        return ""
    if n <= 3:
        return name[0] + "*" * (n - 1)
    stars = max(1, n - 4)
    return name[:2] + "*" * stars + name[-2:]
