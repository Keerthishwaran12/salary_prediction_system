"""
Salary Prediction System - Dataset Generator
Generates a realistic training dataset for salary prediction
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

def generate_salary_dataset(n_samples=5000):
    """Generate a realistic salary dataset"""

    # Define categories
    job_titles = [
        'Software Engineer', 'Data Scientist', 'Product Manager', 'DevOps Engineer',
        'UX Designer', 'Data Analyst', 'Machine Learning Engineer', 'Backend Developer',
        'Frontend Developer', 'Full Stack Developer', 'Cloud Architect', 'Security Engineer',
        'QA Engineer', 'Business Analyst', 'Scrum Master', 'Database Administrator'
    ]

    education_levels = ['High School', "Bachelor's", "Master's", 'PhD', 'Associate']

    industries = [
        'Technology', 'Finance', 'Healthcare', 'Education', 'Retail',
        'Manufacturing', 'Consulting', 'Media', 'Government', 'Startup'
    ]

    cities = [
        'San Francisco', 'New York', 'Seattle', 'Austin', 'Boston',
        'Chicago', 'Los Angeles', 'Denver', 'Atlanta', 'Remote'
    ]

    employment_types = ['Full-time', 'Part-time', 'Contract', 'Freelance']

    # Base salaries per job title
    base_salaries = {
        'Software Engineer': 110000,
        'Data Scientist': 115000,
        'Product Manager': 120000,
        'DevOps Engineer': 108000,
        'UX Designer': 95000,
        'Data Analyst': 85000,
        'Machine Learning Engineer': 125000,
        'Backend Developer': 108000,
        'Frontend Developer': 100000,
        'Full Stack Developer': 108000,
        'Cloud Architect': 130000,
        'Security Engineer': 115000,
        'QA Engineer': 80000,
        'Business Analyst': 88000,
        'Scrum Master': 100000,
        'Database Administrator': 95000
    }

    # Education multipliers
    edu_multipliers = {
        'High School': 0.75,
        'Associate': 0.85,
        "Bachelor's": 1.0,
        "Master's": 1.18,
        'PhD': 1.30
    }

    # Industry multipliers
    industry_multipliers = {
        'Technology': 1.20,
        'Finance': 1.25,
        'Healthcare': 1.05,
        'Education': 0.85,
        'Retail': 0.80,
        'Manufacturing': 0.90,
        'Consulting': 1.15,
        'Media': 0.95,
        'Government': 0.88,
        'Startup': 1.10
    }

    # City multipliers (cost of living)
    city_multipliers = {
        'San Francisco': 1.35,
        'New York': 1.30,
        'Seattle': 1.20,
        'Austin': 1.05,
        'Boston': 1.15,
        'Chicago': 1.10,
        'Los Angeles': 1.18,
        'Denver': 1.08,
        'Atlanta': 1.00,
        'Remote': 1.05
    }

    # Employment type multipliers
    employment_multipliers = {
        'Full-time': 1.0,
        'Part-time': 0.55,
        'Contract': 1.15,
        'Freelance': 1.08
    }

    records = []

    for _ in range(n_samples):
        job = np.random.choice(job_titles)
        education = np.random.choice(education_levels, p=[0.05, 0.40, 0.35, 0.10, 0.10])
        industry = np.random.choice(industries)
        city = np.random.choice(cities)
        employment = np.random.choice(employment_types, p=[0.75, 0.05, 0.12, 0.08])

        years_exp = np.random.exponential(5)
        years_exp = max(0, min(30, years_exp))

        age = int(22 + years_exp + np.random.normal(2, 2))
        age = max(21, min(65, age))

        skills_count = np.random.randint(3, 20)
        certifications = np.random.randint(0, 6)
        performance_rating = np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.10, 0.35, 0.35, 0.15])
        company_size = np.random.choice(['Small (<50)', 'Medium (50-500)', 'Large (500-5000)', 'Enterprise (5000+)'],
                                         p=[0.15, 0.25, 0.35, 0.25])

        # Base salary calculation
        base = base_salaries[job]
        salary = base
        salary *= edu_multipliers[education]
        salary *= industry_multipliers[industry]
        salary *= city_multipliers[city]
        salary *= employment_multipliers[employment]

        # Experience effect (logarithmic growth)
        exp_bonus = 1 + 0.035 * years_exp - 0.0005 * years_exp**2
        salary *= max(exp_bonus, 0.7)

        # Skills effect
        salary *= (1 + skills_count * 0.008)

        # Certifications
        salary *= (1 + certifications * 0.03)

        # Performance rating
        salary *= (0.85 + performance_rating * 0.07)

        # Company size
        size_multipliers = {
            'Small (<50)': 0.88,
            'Medium (50-500)': 0.97,
            'Large (500-5000)': 1.05,
            'Enterprise (5000+)': 1.12
        }
        salary *= size_multipliers[company_size]

        # Add noise
        noise = np.random.normal(0, 0.08)
        salary *= (1 + noise)
        salary = max(30000, int(salary))

        records.append({
            'age': age,
            'education_level': education,
            'job_title': job,
            'years_experience': round(years_exp, 1),
            'industry': industry,
            'city': city,
            'employment_type': employment,
            'skills_count': skills_count,
            'certifications': certifications,
            'performance_rating': performance_rating,
            'company_size': company_size,
            'salary': salary
        })

    df = pd.DataFrame(records)

    # Inject some missing values (realistic data)
    missing_mask = np.random.random(size=(len(df), 3)) < 0.03
    df.loc[missing_mask[:, 0], 'certifications'] = np.nan
    df.loc[missing_mask[:, 1], 'performance_rating'] = np.nan
    df.loc[missing_mask[:, 2], 'years_experience'] = np.nan

    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    print("🔄 Generating salary dataset...")
    df = generate_salary_dataset(5000)
    df.to_csv("data/salary_data.csv", index=False)
    print(f"✅ Dataset saved: data/salary_data.csv")
    print(f"   Shape: {df.shape}")
    print(f"\n📊 Sample:\n{df.head()}")
    print(f"\n📈 Salary Stats:\n{df['salary'].describe()}")