from preprocessing import generate_synthetic_data, DISEASES

if __name__ == "__main__":
    for disease in DISEASES.keys():
        generate_synthetic_data(disease)
        print(f"Generated {disease} dataset")