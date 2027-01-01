"""Generate the sample dataset: 34 diverse resumes (.txt/.pdf/.docx) and
7 job descriptions (.txt), used to exercise resume_rag.py and job_matcher.py.

This is a one-time setup script for sample/demo data. Only needs
'fpdf2' + 'python-docx' (already in requirements.txt) to run.

Usage:
    python scripts/generate_dataset.py
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
RESUMES_DIR = ROOT / "resumes"
JOBS_DIR = ROOT / "job_descriptions"

# ---------------------------------------------------------------------------
# Resume data: (name, email, phone, category, years, skills, experience, education, format)
# experience: list of (title, company, period, bullets)
# education: (degree, school, year)
# ---------------------------------------------------------------------------

CANDIDATES = [
    dict(
        name="Rahul Verma", email="rahul.verma@example.com", phone="+91-9811100101",
        category="Python Backend Developer", years=6,
        skills=["Python", "Django", "FastAPI", "PostgreSQL", "Docker", "AWS", "Redis", "REST APIs"],
        summary="Backend engineer with 6 years of experience designing and scaling Python APIs for high-traffic products.",
        experience=[
            ("Senior Backend Engineer", "TechNova Solutions", "2021 - Present", [
                "Led migration of a monolithic Django app to FastAPI microservices, cutting p95 latency by 40%",
                "Designed PostgreSQL schema and Redis caching layer serving 2M+ daily API requests",
            ]),
            ("Backend Engineer", "Orbit Software", "2018 - 2021", [
                "Built REST APIs with Django REST Framework for an e-commerce platform",
                "Set up Docker-based CI/CD pipeline on AWS ECS",
            ]),
        ],
        education=("B.Tech in Computer Science", "Delhi Technological University", "2018"),
        fmt="txt",
    ),
    dict(
        name="Priyanka Reddy", email="priyanka.reddy@example.com", phone="+91-9811100102",
        category="Python Backend Developer", years=3,
        skills=["Python", "Flask", "REST APIs", "MySQL", "Celery", "Docker"],
        summary="Backend developer with 3 years of experience building Flask APIs and asynchronous task pipelines.",
        experience=[
            ("Software Engineer", "CloudSpark Inc", "2022 - Present", [
                "Built Flask-based REST APIs for a SaaS billing platform",
                "Implemented Celery task queues for async invoice generation",
            ]),
            ("Junior Developer", "ByteWorks", "2021 - 2022", [
                "Maintained MySQL-backed internal tools and fixed production bugs",
            ]),
        ],
        education=("B.E. in Computer Science", "Osmania University", "2021"),
        fmt="pdf",
    ),
    dict(
        name="Amit Kulkarni", email="amit.kulkarni@example.com", phone="+91-9811100103",
        category="Python Backend Developer", years=9,
        skills=["Python", "Django", "Microservices", "Kubernetes", "GraphQL", "PostgreSQL", "Kafka"],
        summary="Staff backend engineer with 9 years of experience architecting Python microservices at scale.",
        experience=[
            ("Staff Software Engineer", "FinEdge Technologies", "2019 - Present", [
                "Architected a Kubernetes-deployed microservices platform processing 50M+ transactions/month",
                "Introduced GraphQL gateway unifying 12 internal Django services",
            ]),
            ("Senior Developer", "Quantify Systems", "2015 - 2019", [
                "Built Kafka-based event pipelines for real-time fraud detection",
            ]),
        ],
        education=("M.Tech in Computer Science", "IIT Bombay", "2015"),
        fmt="docx",
    ),
    dict(
        name="Sneha Kapoor", email="sneha.kapoor@example.com", phone="+91-9811100104",
        category="Data Scientist", years=5,
        skills=["Python", "Pandas", "Scikit-learn", "TensorFlow", "SQL", "Tableau", "Statistics"],
        summary="Data scientist with 5 years of experience building predictive models and analytics dashboards.",
        experience=[
            ("Data Scientist", "DataWise Analytics", "2021 - Present", [
                "Built churn prediction models with scikit-learn improving retention campaign ROI by 25%",
                "Created Tableau dashboards used by leadership for weekly business reviews",
            ]),
            ("Data Analyst", "MarketPulse", "2019 - 2021", [
                "Ran SQL-based cohort analyses and A/B test evaluations",
            ]),
        ],
        education=("M.Sc. in Statistics", "University of Hyderabad", "2019"),
        fmt="txt",
    ),
    dict(
        name="Arjun Mehta", email="arjun.mehta@example.com", phone="+91-9811100105",
        category="Machine Learning Engineer", years=4,
        skills=["Python", "PyTorch", "MLflow", "AWS SageMaker", "Docker", "Machine Learning"],
        summary="ML engineer with 4 years of experience training and deploying deep learning models in production.",
        experience=[
            ("Machine Learning Engineer", "NeuralWorks AI", "2022 - Present", [
                "Trained and deployed PyTorch computer-vision models to AWS SageMaker endpoints",
                "Built MLflow-based experiment tracking used across a 6-person ML team",
            ]),
            ("ML Intern", "VisionLabs", "2021 - 2022", [
                "Prototyped image classification models for quality-control automation",
            ]),
        ],
        education=("B.Tech in Computer Science", "VIT Vellore", "2021"),
        fmt="pdf",
    ),
    dict(
        name="Divya Nair", email="divya.nair@example.com", phone="+91-9811100106",
        category="Data Scientist", years=7,
        skills=["Python", "R", "Machine Learning", "NLP", "Spark", "Deep Learning"],
        summary="Senior data scientist with 7 years of experience across NLP and large-scale machine learning.",
        experience=[
            ("Senior Data Scientist", "InsightCore Labs", "2020 - Present", [
                "Led an NLP team building document classification models with Spark MLlib at scale",
                "Published internal research on transformer-based text summarization",
            ]),
            ("Data Scientist", "Metrics360", "2017 - 2020", [
                "Built R-based statistical models for customer segmentation",
            ]),
        ],
        education=("Ph.D. in Data Science", "IISc Bangalore", "2017"),
        fmt="docx",
    ),
    dict(
        name="Karthik Subramanian", email="karthik.s@example.com", phone="+91-9811100107",
        category="DevOps Engineer", years=6,
        skills=["AWS", "Terraform", "Kubernetes", "Jenkins", "Docker", "Ansible", "CI/CD"],
        summary="DevOps engineer with 6 years of experience automating cloud infrastructure and deployment pipelines.",
        experience=[
            ("DevOps Engineer", "CloudOps Systems", "2021 - Present", [
                "Managed multi-region AWS infrastructure via Terraform for a 40-service platform",
                "Built Jenkins CI/CD pipelines cutting deployment time from hours to minutes",
            ]),
            ("Systems Engineer", "InfraCore", "2018 - 2021", [
                "Automated server provisioning with Ansible across 200+ VMs",
            ]),
        ],
        education=("B.Tech in Information Technology", "Anna University", "2018"),
        fmt="txt",
    ),
    dict(
        name="Neha Joshi", email="neha.joshi@example.com", phone="+91-9811100108",
        category="Cloud Engineer", years=4,
        skills=["Azure", "Terraform", "CI/CD", "Docker", "Python", "Kubernetes"],
        summary="Cloud engineer with 4 years of experience building CI/CD pipelines and Azure infrastructure as code.",
        experience=[
            ("Cloud Engineer", "SkyBridge Cloud", "2022 - Present", [
                "Migrated on-prem workloads to Azure Kubernetes Service with Terraform modules",
                "Built GitHub Actions CI/CD pipelines for 15+ microservices",
            ]),
            ("Junior Cloud Engineer", "NetSphere", "2020 - 2022", [
                "Maintained Azure DevOps release pipelines",
            ]),
        ],
        education=("B.E. in Computer Engineering", "Pune University", "2020"),
        fmt="pdf",
    ),
    dict(
        name="Rohit Bansal", email="rohit.bansal@example.com", phone="+91-9811100109",
        category="Site Reliability Engineer", years=8,
        skills=["GCP", "Kubernetes", "Prometheus", "Grafana", "Go", "DevOps"],
        summary="SRE with 8 years of experience running large Kubernetes platforms on Google Cloud.",
        experience=[
            ("Senior SRE", "ScaleUp Infra", "2019 - Present", [
                "Operated a 500-node GKE cluster with Prometheus/Grafana-based observability",
                "Wrote Go tooling to automate incident response and reduce MTTR by 35%",
            ]),
            ("Systems Administrator", "NetCore Hosting", "2016 - 2019", [
                "Managed Linux infrastructure and on-call rotations for hosting services",
            ]),
        ],
        education=("M.Tech in Computer Science", "IIT Delhi", "2016"),
        fmt="docx",
    ),
    dict(
        name="Ishita Malhotra", email="ishita.malhotra@example.com", phone="+91-9811100110",
        category="Frontend Developer", years=4,
        skills=["React", "TypeScript", "Redux", "Next.js", "CSS", "JavaScript"],
        summary="Frontend developer with 4 years of experience building React applications with TypeScript.",
        experience=[
            ("Frontend Developer", "PixelForge Studio", "2022 - Present", [
                "Built a Next.js + TypeScript design system used across 8 product teams",
                "Improved Lighthouse performance scores from 61 to 96",
            ]),
            ("UI Developer", "WebNest", "2020 - 2022", [
                "Developed React/Redux components for a customer support dashboard",
            ]),
        ],
        education=("B.Tech in Computer Science", "NIT Surathkal", "2020"),
        fmt="txt",
    ),
    dict(
        name="Vivek Rao", email="vivek.rao@example.com", phone="+91-9811100111",
        category="Frontend Developer", years=6,
        skills=["React", "Vue.js", "JavaScript", "Webpack", "Accessibility", "CSS"],
        summary="Frontend engineer with 6 years of experience across React and Vue.js single-page applications.",
        experience=[
            ("Senior Frontend Engineer", "WebCraft Digital", "2020 - Present", [
                "Led a React migration from a legacy jQuery codebase for a media platform",
                "Championed WCAG 2.1 accessibility improvements across the product",
            ]),
            ("Frontend Developer", "Appvantage", "2017 - 2020", [
                "Built Vue.js components for internal admin tools",
            ]),
        ],
        education=("B.E. in Information Technology", "Mumbai University", "2017"),
        fmt="pdf",
    ),
    dict(
        name="Ananya Iyer", email="ananya.iyer@example.com", phone="+91-9811100112",
        category="Frontend Developer", years=2,
        skills=["React", "JavaScript", "Tailwind CSS", "Figma", "HTML"],
        summary="Frontend developer with 2 years of experience building responsive React interfaces.",
        experience=[
            ("Frontend Developer", "BrightPixel Tech", "2023 - Present", [
                "Built responsive React + Tailwind CSS marketing pages",
                "Collaborated with designers in Figma to implement pixel-accurate UI",
            ]),
        ],
        education=("B.Tech in Computer Science and Engineering", "SRM University", "2023"),
        fmt="docx",
    ),
    dict(
        name="Suresh Pillai", email="suresh.pillai@example.com", phone="+91-9811100113",
        category="Java Backend Developer", years=10,
        skills=["Java", "Spring Boot", "Hibernate", "Kafka", "Microservices", "MySQL"],
        summary="Principal Java engineer with 10 years of experience building enterprise-grade backend systems.",
        experience=[
            ("Principal Engineer", "Enterprise Systems Ltd", "2018 - Present", [
                "Designed a Spring Boot microservices architecture handling 100M+ daily events via Kafka",
                "Mentored a team of 8 backend engineers across 4 product lines",
            ]),
            ("Senior Java Developer", "CoreBank Technologies", "2013 - 2018", [
                "Built Hibernate-based transaction processing systems for banking clients",
            ]),
        ],
        education=("B.E. in Computer Science", "Anna University", "2013"),
        fmt="txt",
    ),
    dict(
        name="Meenal Deshpande", email="meenal.deshpande@example.com", phone="+91-9811100114",
        category="Java Backend Developer", years=5,
        skills=["Java", "Spring", "REST APIs", "MySQL", "JUnit", "Microservices"],
        summary="Java backend developer with 5 years of experience building and testing REST services.",
        experience=[
            ("Java Developer", "CoreLogic Software", "2021 - Present", [
                "Built Spring Boot REST APIs for a logistics tracking platform",
                "Increased unit test coverage to 90% using JUnit and Mockito",
            ]),
            ("Associate Developer", "Infotech Solutions", "2019 - 2021", [
                "Maintained MySQL-backed order management services",
            ]),
        ],
        education=("B.Tech in Information Technology", "Pune Institute of Technology", "2019"),
        fmt="pdf",
    ),
    dict(
        name="Aakash Trivedi", email="aakash.trivedi@example.com", phone="+91-9811100115",
        category="Blockchain Developer", years=4,
        skills=["Solidity", "Ethereum", "Web3.js", "Smart Contracts", "Hardhat", "JavaScript"],
        summary="Blockchain developer with 4 years of experience building and auditing Ethereum smart contracts.",
        experience=[
            ("Blockchain Developer", "ChainForge Labs", "2022 - Present", [
                "Wrote and deployed Solidity smart contracts for a DeFi lending protocol",
                "Set up Hardhat test suites and gas-optimization reviews for every contract release",
            ]),
            ("Junior Blockchain Developer", "TokenWorks", "2021 - 2022", [
                "Built Web3.js frontend integrations for an NFT marketplace",
            ]),
        ],
        education=("B.Tech in Computer Science", "IIIT Hyderabad", "2021"),
        fmt="docx",
    ),
    dict(
        name="Ritu Chawla", email="ritu.chawla@example.com", phone="+91-9811100116",
        category="Blockchain Developer", years=3,
        skills=["Solidity", "Rust", "DeFi", "Polygon", "IPFS", "Smart Contracts"],
        summary="Blockchain developer with 3 years of experience across Solidity and Rust-based chain development.",
        experience=[
            ("Blockchain Engineer", "CryptoBuild Technologies", "2022 - Present", [
                "Built DeFi yield-farming smart contracts deployed on Polygon",
                "Implemented IPFS-based decentralized storage for an NFT platform",
            ]),
            ("Software Engineer Intern", "ChainLabs", "2021 - 2022", [
                "Prototyped Rust-based Solana program modules",
            ]),
        ],
        education=("M.Tech in Computer Science", "BITS Pilani", "2021"),
        fmt="txt",
    ),
    dict(
        name="Farhan Ahmed", email="farhan.ahmed@example.com", phone="+91-9811100117",
        category="iOS Developer", years=5,
        skills=["Swift", "SwiftUI", "Xcode", "CoreData", "REST APIs", "iOS"],
        summary="iOS developer with 5 years of experience shipping SwiftUI-based consumer applications.",
        experience=[
            ("Senior iOS Developer", "AppSphere Mobile", "2021 - Present", [
                "Rebuilt a flagship app in SwiftUI, cutting crash rate by 60%",
                "Integrated CoreData-backed offline sync with REST API backends",
            ]),
            ("iOS Developer", "Mobilify", "2019 - 2021", [
                "Shipped and maintained a UIKit-based fitness tracking app",
            ]),
        ],
        education=("B.Tech in Computer Science", "Jamia Millia Islamia", "2019"),
        fmt="pdf",
    ),
    dict(
        name="Pooja Rathi", email="pooja.rathi@example.com", phone="+91-9811100118",
        category="Android Developer", years=4,
        skills=["Kotlin", "Java", "Android Jetpack", "Firebase", "REST APIs"],
        summary="Android developer with 4 years of experience building Kotlin apps with Jetpack architecture.",
        experience=[
            ("Android Developer", "MobileFirst Labs", "2022 - Present", [
                "Migrated a Java codebase to Kotlin with Jetpack Compose UI",
                "Integrated Firebase Analytics and Crashlytics across the app",
            ]),
            ("Junior Android Developer", "AppNation", "2020 - 2022", [
                "Built REST API integrations for an e-commerce Android app",
            ]),
        ],
        education=("B.E. in Computer Engineering", "Gujarat Technological University", "2020"),
        fmt="docx",
    ),
    dict(
        name="Manish Agarwal", email="manish.agarwal@example.com", phone="+91-9811100119",
        category="QA Automation Engineer", years=6,
        skills=["Selenium", "Python", "Pytest", "CI/CD", "API Testing", "Test Automation"],
        summary="QA automation engineer with 6 years of experience building Python-based test frameworks.",
        experience=[
            ("QA Automation Lead", "QualityFirst Systems", "2021 - Present", [
                "Built a Selenium + Pytest framework covering 400+ regression test cases",
                "Integrated automated API testing into the CI/CD pipeline, catching bugs pre-release",
            ]),
            ("QA Engineer", "TestNest", "2018 - 2021", [
                "Wrote manual and automated test plans for a fintech web app",
            ]),
        ],
        education=("B.Tech in Information Technology", "Rajasthan Technical University", "2018"),
        fmt="txt",
    ),
    dict(
        name="Swati Bhatt", email="swati.bhatt@example.com", phone="+91-9811100120",
        category="QA Engineer", years=3,
        skills=["Cypress", "JavaScript", "Manual Testing", "JIRA", "Test Automation"],
        summary="QA engineer with 3 years of experience in manual and Cypress-based automated testing.",
        experience=[
            ("QA Engineer", "TestPro Solutions", "2022 - Present", [
                "Built Cypress end-to-end test suites for a SaaS dashboard",
                "Managed test case tracking and bug triage in JIRA",
            ]),
            ("Junior QA Tester", "AppCheck", "2021 - 2022", [
                "Performed manual regression testing across web and mobile",
            ]),
        ],
        education=("B.Sc. in Computer Science", "Delhi University", "2021"),
        fmt="pdf",
    ),
    dict(
        name="Nikhil Chandra", email="nikhil.chandra@example.com", phone="+91-9811100121",
        category="Data Engineer", years=5,
        skills=["Python", "Apache Spark", "Airflow", "Kafka", "SQL", "AWS Glue"],
        summary="Data engineer with 5 years of experience building large-scale Spark and Airflow pipelines.",
        experience=[
            ("Data Engineer", "DataStream Corp", "2021 - Present", [
                "Built Airflow-orchestrated Spark pipelines processing 5TB of data daily",
                "Migrated batch ETL jobs to AWS Glue, cutting compute costs by 30%",
            ]),
            ("Associate Data Engineer", "InfoGrid", "2019 - 2021", [
                "Built Kafka-based streaming ingestion for clickstream data",
            ]),
        ],
        education=("M.Tech in Computer Science", "IIT Kharagpur", "2019"),
        fmt="docx",
    ),
    dict(
        name="Ritika Saxena", email="ritika.saxena@example.com", phone="+91-9811100122",
        category="Data Engineer", years=3,
        skills=["Python", "ETL", "Snowflake", "dbt", "SQL"],
        summary="Data engineer with 3 years of experience building ETL pipelines and Snowflake data models.",
        experience=[
            ("Data Engineer", "PipelineWorks Inc", "2022 - Present", [
                "Built dbt models on Snowflake powering executive reporting dashboards",
                "Wrote Python ETL scripts consolidating data from 10+ source systems",
            ]),
            ("Data Analyst", "MetricLab", "2021 - 2022", [
                "Wrote SQL reports for the marketing analytics team",
            ]),
        ],
        education=("B.Tech in Computer Science", "Amity University", "2021"),
        fmt="txt",
    ),
    dict(
        name="Deepak Menon", email="deepak.menon@example.com", phone="+91-9811100123",
        category="Cybersecurity Engineer", years=7,
        skills=["Penetration Testing", "SIEM", "Python", "Network Security", "CISSP"],
        summary="Cybersecurity engineer with 7 years of experience in penetration testing and network defense.",
        experience=[
            ("Senior Security Engineer", "SecureNet Defense", "2020 - Present", [
                "Led penetration testing engagements for enterprise clients, reporting 200+ vulnerabilities",
                "Built Python tooling to automate SIEM alert triage",
            ]),
            ("Security Analyst", "GuardPoint", "2017 - 2020", [
                "Monitored network security events and responded to incidents",
            ]),
        ],
        education=("B.Tech in Information Technology", "PES University", "2017"),
        fmt="pdf",
    ),
    dict(
        name="Kavya Ramesh", email="kavya.ramesh@example.com", phone="+91-9811100124",
        category="Security Analyst", years=3,
        skills=["SOC", "Threat Analysis", "Python", "Splunk", "Network Security"],
        summary="Security analyst with 3 years of experience in SOC operations and threat analysis.",
        experience=[
            ("SOC Analyst", "CyberShield Solutions", "2022 - Present", [
                "Investigated Splunk-based security alerts across a 5,000-endpoint network",
                "Wrote Python scripts to automate recurring threat-intel lookups",
            ]),
            ("Junior Security Analyst", "NetGuard", "2021 - 2022", [
                "Assisted in vulnerability scanning and patch management",
            ]),
        ],
        education=("B.E. in Computer Science", "Visvesvaraya Technological University", "2021"),
        fmt="docx",
    ),
    dict(
        name="Rajesh Khanna", email="rajesh.khanna@example.com", phone="+91-9811100125",
        category=".NET Developer", years=8,
        skills=["C#", ".NET Core", "Azure", "SQL Server", "Microservices"],
        summary=".NET developer with 8 years of experience building enterprise C# applications on Azure.",
        experience=[
            ("Senior .NET Developer", "TechBridge Enterprises", "2019 - Present", [
                "Migrated a monolithic .NET Framework app to .NET Core microservices on Azure",
                "Designed SQL Server schemas for a multi-tenant SaaS platform",
            ]),
            ("Software Engineer", "Systemix", "2015 - 2019", [
                "Built ASP.NET MVC applications for insurance clients",
            ]),
        ],
        education=("B.Tech in Computer Science", "Manipal Institute of Technology", "2015"),
        fmt="txt",
    ),
    dict(
        name="Simran Kaur", email="simran.kaur@example.com", phone="+91-9811100126",
        category=".NET Developer", years=4,
        skills=["C#", "ASP.NET", "Entity Framework", "Azure Functions", "SQL Server"],
        summary=".NET developer with 4 years of experience building ASP.NET web applications and Azure Functions.",
        experience=[
            ("Software Engineer", "NorthStar Software", "2022 - Present", [
                "Built serverless Azure Functions for order-processing workflows",
                "Used Entity Framework Core for SQL Server data access layers",
            ]),
            ("Associate Software Engineer", "Codeline Systems", "2020 - 2022", [
                "Maintained ASP.NET MVC internal tools",
            ]),
        ],
        education=("B.E. in Information Technology", "Thapar University", "2020"),
        fmt="pdf",
    ),
    dict(
        name="Varun Prasad", email="varun.prasad@example.com", phone="+91-9811100127",
        category="Go Backend Developer", years=5,
        skills=["Go", "gRPC", "PostgreSQL", "Kubernetes", "Docker"],
        summary="Backend engineer with 5 years of experience building high-throughput Go services.",
        experience=[
            ("Backend Engineer", "GoFast Systems", "2021 - Present", [
                "Built gRPC-based Go microservices handling 10K+ requests/second",
                "Deployed services to Kubernetes with zero-downtime rolling updates",
            ]),
            ("Software Engineer", "Nimbus Data", "2019 - 2021", [
                "Wrote Go services backed by PostgreSQL for a logistics platform",
            ]),
        ],
        education=("B.Tech in Computer Science", "IIT Guwahati", "2019"),
        fmt="docx",
    ),
    dict(
        name="Ayesha Siddiqui", email="ayesha.siddiqui@example.com", phone="+91-9811100128",
        category="Go Developer", years=3,
        skills=["Go", "REST APIs", "Redis", "Docker", "PostgreSQL"],
        summary="Go developer with 3 years of experience building REST APIs and caching layers.",
        experience=[
            ("Go Developer", "VelocityStack Inc", "2022 - Present", [
                "Built Go REST APIs with Redis caching for a real-time pricing engine",
                "Containerized services with Docker for staging and production environments",
            ]),
            ("Junior Developer", "SwiftCode Labs", "2021 - 2022", [
                "Maintained internal Go tooling for deployment automation",
            ]),
        ],
        education=("B.Tech in Information Technology", "NIT Warangal", "2021"),
        fmt="txt",
    ),
    dict(
        name="Rohan Ghosh", email="rohan.ghosh@example.com", phone="+91-9811100129",
        category="NLP Engineer", years=4,
        skills=["Python", "Transformers", "LangChain", "spaCy", "NLP", "LLM fine-tuning"],
        summary="NLP engineer with 4 years of experience building transformer-based text processing systems.",
        experience=[
            ("NLP Engineer", "LinguaAI Labs", "2022 - Present", [
                "Fine-tuned transformer models for domain-specific document classification",
                "Built a LangChain-based retrieval pipeline for an internal knowledge assistant",
            ]),
            ("Machine Learning Intern", "TextMind", "2021 - 2022", [
                "Built spaCy-based named entity recognition pipelines",
            ]),
        ],
        education=("M.Tech in Artificial Intelligence", "IIT Madras", "2021"),
        fmt="pdf",
    ),
    dict(
        name="Tanya Bhalla", email="tanya.bhalla@example.com", phone="+91-9811100130",
        category="LLM Engineer", years=2,
        skills=["Python", "OpenAI API", "LangChain", "Vector Databases", "Prompt Engineering"],
        summary="LLM engineer with 2 years of experience building retrieval-augmented generation applications.",
        experience=[
            ("LLM Engineer", "GenAI Works", "2023 - Present", [
                "Built a RAG pipeline over ChromaDB powering a customer-support chatbot",
                "Designed prompt templates and evaluation harnesses for LLM-based agents",
            ]),
        ],
        education=("B.Tech in Computer Science", "Delhi Technological University", "2023"),
        fmt="docx",
    ),
    dict(
        name="Harish Nambiar", email="harish.nambiar@example.com", phone="+91-9811100131",
        category="Site Reliability Engineer", years=6,
        skills=["Kubernetes", "Prometheus", "Go", "Python", "Incident Management"],
        summary="SRE with 6 years of experience running production Kubernetes platforms and leading incident response.",
        experience=[
            ("SRE", "UptimeWorks", "2021 - Present", [
                "Ran on-call rotations for a Kubernetes platform serving 99.95% uptime SLA",
                "Built Prometheus alerting rules and Go automation for auto-remediation",
            ]),
            ("DevOps Engineer", "ServerLine", "2019 - 2021", [
                "Automated infrastructure provisioning with Python and Ansible",
            ]),
        ],
        education=("B.Tech in Computer Science", "COEP Pune", "2019"),
        fmt="txt",
    ),
    dict(
        name="Preeti Vora", email="preeti.vora@example.com", phone="+91-9811100132",
        category="Site Reliability Engineer", years=4,
        skills=["AWS", "Terraform", "Monitoring", "Python", "On-call"],
        summary="SRE with 4 years of experience managing AWS infrastructure reliability and monitoring.",
        experience=[
            ("SRE", "ReliableOps Inc", "2022 - Present", [
                "Built Terraform-managed AWS infrastructure with automated failover",
                "Wrote Python-based monitoring scripts reducing alert noise by 50%",
            ]),
            ("Cloud Support Engineer", "HostRight", "2020 - 2022", [
                "Handled AWS infrastructure support tickets and incident triage",
            ]),
        ],
        education=("B.E. in Computer Engineering", "Mumbai University", "2020"),
        fmt="pdf",
    ),
    dict(
        name="Sanjay Oberoi", email="sanjay.oberoi@example.com", phone="+91-9811100133",
        category="UI/UX Designer", years=5,
        skills=["Figma", "Sketch", "User Research", "Prototyping", "Design Systems"],
        summary="UI/UX designer with 5 years of experience building design systems and running user research.",
        experience=[
            ("Senior Product Designer", "DesignHive Studio", "2021 - Present", [
                "Built a Figma-based design system adopted across 10 product squads",
                "Ran user research studies informing a major onboarding redesign",
            ]),
            ("Product Designer", "Formcraft", "2019 - 2021", [
                "Designed prototypes and interaction flows for a fintech app",
            ]),
        ],
        education=("B.Des in Interaction Design", "National Institute of Design", "2019"),
        fmt="docx",
    ),
    dict(
        name="Alisha Fernandes", email="alisha.fernandes@example.com", phone="+91-9811100134",
        category="UI/UX Designer", years=3,
        skills=["Figma", "Adobe XD", "Wireframing", "Usability Testing"],
        summary="UI/UX designer with 3 years of experience in wireframing and usability testing.",
        experience=[
            ("Product Designer", "Creativa Design Co", "2022 - Present", [
                "Designed wireframes and high-fidelity Figma prototypes for a travel booking app",
                "Ran usability testing sessions that shaped the checkout flow redesign",
            ]),
            ("Junior Designer", "PixelHouse", "2021 - 2022", [
                "Created Adobe XD mockups for marketing landing pages",
            ]),
        ],
        education=("B.Des in Visual Communication", "Srishti Institute", "2021"),
        fmt="txt",
    ),
]

# ---------------------------------------------------------------------------
# Job descriptions: (filename, title, body)
# ---------------------------------------------------------------------------

JOB_DESCRIPTIONS = [
    (
        "senior_python_backend_developer.txt",
        "Senior Python Backend Developer",
        """Senior Python Backend Developer

We are hiring a Senior Python Backend Developer to design and scale the
APIs powering our platform.

Must-have requirements:
- 5+ years of Python experience
- Strong experience with Django or FastAPI
- Experience with PostgreSQL and REST API design

Responsibilities:
- Design and build scalable backend services in Python
- Own PostgreSQL schema design and query performance
- Deploy and operate services on AWS using Docker
- Collaborate with frontend and product teams on API contracts

Nice to have:
- Experience with Kubernetes and microservices architecture
- Familiarity with Redis caching and Kafka event streaming
""",
    ),
    (
        "machine_learning_engineer.txt",
        "Machine Learning Engineer",
        """Machine Learning Engineer

We are looking for a Machine Learning Engineer to build and deploy
predictive models into production.

Must-have requirements:
- 3+ years of Python and machine learning experience
- Hands-on experience with TensorFlow or PyTorch
- Experience deploying models to a cloud platform (AWS, GCP, or Azure)

Responsibilities:
- Train, evaluate, and deploy machine learning models
- Build MLOps pipelines for experiment tracking and model monitoring
- Partner with data scientists to productionize research prototypes

Nice to have:
- Experience with MLflow or similar experiment tracking tools
- Background in NLP or computer vision
""",
    ),
    (
        "devops_cloud_infrastructure_engineer.txt",
        "DevOps / Cloud Infrastructure Engineer",
        """DevOps / Cloud Infrastructure Engineer

We need a DevOps engineer to own our cloud infrastructure and deployment
pipelines.

Must-have requirements:
- 4+ years of DevOps or cloud infrastructure experience
- Strong experience with Kubernetes and Terraform
- Experience with at least one major cloud provider (AWS, Azure, or GCP)

Responsibilities:
- Manage infrastructure as code with Terraform
- Operate and scale Kubernetes clusters
- Build and maintain CI/CD pipelines
- Improve system reliability and observability

Nice to have:
- Experience with Prometheus/Grafana monitoring
- Scripting experience in Python or Go
""",
    ),
    (
        "frontend_react_developer.txt",
        "Frontend React Developer",
        """Frontend React Developer

We are hiring a Frontend Developer to build fast, accessible user
interfaces with React.

Must-have requirements:
- 3+ years of React experience
- Strong TypeScript skills
- Experience with modern frontend tooling and responsive design

Responsibilities:
- Build and maintain React + TypeScript applications
- Collaborate closely with designers to implement pixel-accurate UI
- Improve frontend performance and accessibility

Nice to have:
- Experience with Next.js
- Familiarity with design systems
""",
    ),
    (
        "blockchain_web3_developer.txt",
        "Blockchain / Web3 Developer",
        """Blockchain / Web3 Developer

We are looking for a Blockchain Developer to build and audit smart
contracts for our DeFi products.

Must-have requirements:
- 2+ years of Solidity experience
- Experience with Ethereum or EVM-compatible chains
- Experience writing and testing smart contracts

Responsibilities:
- Design, implement, and audit Solidity smart contracts
- Write test suites using Hardhat or Foundry
- Integrate smart contracts with Web3.js frontends

Nice to have:
- Experience with Layer-2 networks (Polygon, Arbitrum)
- Rust experience for non-EVM chains
""",
    ),
    (
        "llm_genai_engineer.txt",
        "LLM / GenAI Engineer",
        """LLM / GenAI Engineer

We are building AI-powered products and need an LLM Engineer to design
retrieval-augmented generation systems.

Must-have requirements:
- 2+ years of experience working with LLMs or NLP
- Experience with LangChain or similar orchestration frameworks
- Experience with vector databases and embeddings

Responsibilities:
- Build and optimize RAG pipelines over internal documents
- Design prompt templates and evaluation harnesses
- Integrate LLM APIs (OpenAI, Groq, or similar) into production systems

Nice to have:
- Experience fine-tuning transformer models
- Background in traditional NLP (spaCy, NER, classification)
""",
    ),
    (
        "java_backend_developer.txt",
        "Java Backend Developer",
        """Java Backend Developer

We are hiring a Java Backend Developer to build reliable, high-throughput
enterprise services.

Must-have requirements:
- 5+ years of Java experience
- Strong experience with Spring Boot
- Experience with relational databases (MySQL or PostgreSQL)

Responsibilities:
- Design and build Spring Boot microservices
- Own service reliability, testing, and performance
- Mentor junior engineers on backend best practices

Nice to have:
- Experience with Kafka or other event-streaming platforms
- Experience with Kubernetes-based deployments
""",
    ),
]


def write_txt(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def write_docx(path: Path, text: str) -> None:
    document = Document()
    for line in text.strip("\n").split("\n"):
        document.add_paragraph(line)
    document.save(str(path))


def write_pdf(path: Path, text: str) -> None:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in text.strip("\n").split("\n"):
        pdf.set_x(pdf.l_margin)
        if line.strip():
            pdf.multi_cell(0, 6, line)
        else:
            pdf.ln(6)
    pdf.output(str(path))


WRITERS = {"txt": write_txt, "docx": write_docx, "pdf": write_pdf}


def render_resume(candidate: dict) -> str:
    lines = [
        candidate["name"],
        f"Email: {candidate['email']} | Phone: {candidate['phone']}",
        "",
        "Summary",
        candidate["summary"],
        "",
        "Skills",
        ", ".join(candidate["skills"]),
        "",
        "Experience",
    ]
    for title, company, period, bullets in candidate["experience"]:
        lines.append(f"{title}, {company} ({period})")
        for bullet in bullets:
            lines.append(f"- {bullet}")
    lines.append("")
    lines.append("Education")
    degree, school, year = candidate["education"]
    lines.append(f"{degree}, {school} ({year})")
    return "\n".join(lines) + "\n"


def slugify(name: str) -> str:
    return name.lower().replace(" ", "_").replace(".", "")


def main() -> None:
    RESUMES_DIR.mkdir(parents=True, exist_ok=True)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)

    for candidate in CANDIDATES:
        text = render_resume(candidate)
        out_path = RESUMES_DIR / f"resume_{slugify(candidate['name'])}.{candidate['fmt']}"
        WRITERS[candidate["fmt"]](out_path, text)
        print(f"Created {out_path.relative_to(RESUMES_DIR.parent)}")

    for filename, _title, body in JOB_DESCRIPTIONS:
        out_path = JOBS_DIR / filename
        write_txt(out_path, body)
        print(f"Created {out_path.relative_to(JOBS_DIR.parent)}")

    print(
        f"\nDone. {len(CANDIDATES)} resumes and {len(JOB_DESCRIPTIONS)} "
        f"job descriptions written."
    )


if __name__ == "__main__":
    main()
