"""Deterministic demo data for the college database."""

from __future__ import annotations

import sqlite3
from random import Random


STUDENT_COLUMNS = {
    "department_id": "INTEGER REFERENCES departments(department_id)",
    "home_city": "TEXT",
    "gpa": "REAL CHECK (gpa BETWEEN 0 AND 4)",
    "academic_status": "TEXT CHECK (academic_status IN ('Active', 'Graduated', 'On Leave'))",
    "scholarship_percent": "INTEGER CHECK (scholarship_percent BETWEEN 0 AND 100)",
}

PROGRAMS = (
    ("Artificial Intelligence", 1, (201, 202)),
    ("Computer Science", 2, (203, 204)),
    ("Mathematics", 3, (205, 207)),
    ("Business Analytics", 4, (206, 208)),
)
CITIES = ("Hyderabad", "Bengaluru", "Chennai", "Pune", "Mumbai", "Delhi", "Kochi", "Jaipur")
FIRST_NAMES = (
    "Aditi", "Anika", "Arjun", "Dev", "Diya", "Farah", "Ishan", "Kabir", "Kavya", "Meera",
    "Naina", "Neel", "Nikhil", "Rhea", "Rohan", "Sana", "Siddharth", "Tanvi", "Vihaan", "Yash",
)
SURNAMES = (
    "Agarwal", "Bhat", "Das", "Desai", "Ghosh", "Iyer", "Jain", "Joshi", "Kapoor", "Khan",
    "Kulkarni", "Menon", "Naik", "Nair", "Patel", "Rao", "Reddy", "Shah", "Sharma", "Verma",
)
ORIGINAL_EMAILS = (
    "amira.khan", "oliver.smith", "priya.nair", "jack.taylor", "zara.ali",
    "leo.anderson", "anaya.rao", "mason.thomas", "isha.gupta", "james.white",
)


def seed_student_dataset(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(students)")}
    for name, definition in STUDENT_COLUMNS.items():
        if name not in columns:
            connection.execute(f"ALTER TABLE students ADD COLUMN {name} {definition}")

    original_random = Random(101)
    departments = {program: department for program, department, _ in PROGRAMS}

    def profile(random: Random, year: int) -> tuple[str, float, str, int]:
        status = "Graduated" if year == 2021 else random.choices(("Active", "On Leave"), (94, 6))[0]
        return (
            random.choice(CITIES),
            round(random.triangular(2.0, 4.0, 3.35), 2),
            status,
            random.choices((0, 25, 50, 75, 100), (55, 18, 15, 8, 4))[0],
        )

    for student_id, local_email in enumerate(ORIGINAL_EMAILS, start=101):
        student = connection.execute(
            "SELECT program, enrollment_year FROM students WHERE student_id = ? AND email = ?",
            (student_id, f"{local_email}@example.edu"),
        ).fetchone()
        if student is None:
            continue
        program, year = student
        connection.execute(
            """UPDATE students SET department_id = COALESCE(department_id, ?),
                   home_city = COALESCE(home_city, ?), gpa = COALESCE(gpa, ?),
                   academic_status = COALESCE(academic_status, ?),
                   scholarship_percent = COALESCE(scholarship_percent, ?)
               WHERE student_id = ?""",
            (departments.get(program), *profile(original_random, year), student_id),
        )

    random = Random(2025)
    names = [f"{first} {last}" for first in FIRST_NAMES for last in SURNAMES]
    students = []
    enrollments = []
    for student_id, name in enumerate(random.sample(names, 290), start=111):
        program, department, courses = random.choice(PROGRAMS)
        year = random.choice((2021, 2022, 2023, 2024, 2025))
        email = f"student{student_id}@example.edu"
        city, gpa, status, scholarship = profile(random, year)
        students.append((student_id, name, email, program, year, department, city, gpa, status, scholarship))
        semester = "Spring 2025" if status == "Graduated" else "Fall 2025"
        for course_id in courses:
            grade = None if status == "On Leave" else random.choice(("A", "A-", "B+", "B", "C+"))
            enrollments.append((course_id, semester, grade, student_id, email))

    connection.executemany(
        """INSERT INTO students (student_id, student_name, email, program, enrollment_year,
                   department_id, home_city, gpa, academic_status, scholarship_percent)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING""",
        students,
    )
    connection.executemany(
        """INSERT INTO enrollments (student_id, course_id, semester, grade)
           SELECT student_id, ?, ?, ? FROM students WHERE student_id = ? AND email = ?
           ON CONFLICT (student_id, course_id, semester) DO NOTHING""",
        enrollments,
    )
