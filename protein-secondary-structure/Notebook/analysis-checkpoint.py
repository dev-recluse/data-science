from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sea
from collections import Counter

#To load and print the dataset. 
dataset = load_dataset("proteinea/secondary_structure_prediction")
print("Printing the dataset:")
print(dataset)

#To only use input and dssp3.
main_focus = dataset.select_columns(["input", "dssp3"])
print("Printing two columns from the dataset:")
print(main_focus)

#To access the training data from the train set.
train_dataset = dataset["train"]
print("Printing the data from the 'train' set:")
print(train_dataset)

#Printing/inspecting the first record in the dataset.
print("Printing the first record in the dataset:")
print(train_dataset[0])

#Converting the Hugging Face Dataset to a pandas DataFrame.
df = train_dataset.to_pandas()
print("Printing the data in a DataFrame:")
print(df.head())
print(df.columns)

#To print selected columns using the DataFrame.
print("Printing selected columns using the DataFrame:")
selected = df[["input", "dssp3"]]
print(selected)

#To split train_dataset into 80% training data and 20% test data, then save each part into separate variables.
split_dataset = train_dataset.train_test_split(test_size = 0.20, seed = 42)
train = split_dataset["train"]
test = split_dataset["test"]
print("Splitting the train dataset into 80/20 training/testing:")
print(train)
print(test)

#Creating a DataFrame for each split.
train_df = train.to_pandas()
test_df = test.to_pandas()

#Calculate the protein length.
train_df["sequence_length"] = train_df["input"].str.len()
test_df["sequence_length"] = test_df["input"].str.len()

##Task 2: Creating a graph showing the distribution of protein sequence lengths for the training and testing sets.
#Plot distribution for training data.
print("Creating graph for training data.")
plt.figure(figsize = (10,6))
plt.hist(train_df["sequence_length"], label="Training", color="blue", edgecolor="black", bins=50)
plt.title("Distribution of Protein Sequence Lengths (Training Data)")
plt.xlabel("Sequence Length")
plt.ylabel("Protein Count")
plt.legend()
plt.savefig("Train_prot_length.tiff", format="tiff", dpi=300)
plt.show()

#Plot distribution for test data.
print("Creating graph for test data.")
plt.figure(figsize = (10,6))
plt.hist(test_df["sequence_length"], label="Test", color="darkgreen", edgecolor="black", bins=50)
plt.title("Distribution of Protein Sequence Lengths (Testing Data)")
plt.xlabel("Sequence Length")
plt.ylabel("Protein Count")
plt.legend()
plt.savefig("Test_prot_length.tiff", format="tiff", dpi=300)
plt.show()

##Task 4: Creating a graph showing the number/percentage of residues belonging to each amino acid.
#Creating a list of amino acid codes.
acid_codes = list("ARNDCQEGHILKMFPSTWYV")

#To count the amino acids.
train_counter = Counter("".join(train_df["input"]))
test_counter = Counter("".join(test_df["input"]))

#Creating the DataFrame for the amino acid distributions.
amino_df = pd.DataFrame({
    "Amino Acid": acid_codes,
    "Training": [train_counter.get(codes, 0) for codes in acid_codes],
    "Test": [test_counter.get(codes, 0) for codes in acid_codes]
})

#To convert to percentages.
amino_df["Training_%"] = amino_df["Training"] / amino_df["Training"].sum() * 100
amino_df["Test_%"] = amino_df["Test"] / amino_df["Test"].sum() * 100

#Making the plots
print("Creating amino acid distribution graph.")
sea.set_style("whitegrid")
x = range(len(acid_codes))
width = 0.4
plt.figure(figsize = (12,6))
plt.bar([i - width / 2 for i in x], amino_df["Training"], width=width, label="Training", color="blue")
plt.bar([i + width / 2 for i in x], amino_df["Test"], width=width, label="Test", color="darkgreen")
plt.xticks(x, acid_codes)
plt.xlabel("Amino Acids")
plt.ylabel("Residues (%)")
plt.title("Amino Acid Residue Distribution")
plt.legend()
plt.tight_layout()
plt.savefig("Amino_Acid_Distribution.tiff", format="tiff", dpi=300)
plt.show()

##Task 6: Create a visualization showing the distribution of H/E/C in the training and testing datasets.
#To count the DSSP3 characters.
train_counts = Counter("".join(train_df["dssp3"].dropna().astype(str)))
test_counts = Counter("".join(test_df["dssp3"].dropna().astype(str)))

#To keep only the H/E/C classes.
classes = ["H", "E", "C"]

#Creating the DataFrame for the secondary structure.
secondary_df = pd.DataFrame({
    "Class": classes,
    "Train_data": [train_counts.get(code, 0) for code in classes],
    "Test_data": [test_counts.get(code, 0) for code in classes]
})
print(secondary_df)

#(OPTIONAL) To convert to percentages
secondary_df["Training_%"] = secondary_df["Train_data"] / secondary_df["Train_data"].sum() * 100
secondary_df["Test_%"] = secondary_df["Test_data"] / secondary_df["Test_data"].sum() * 100
print(secondary_df["Training_%"])
print(secondary_df["Test_%"])

#Making the plots
print("Creating secondary structure graph.")
sea.set_style("whitegrid")
x = range(len(classes))
width = 0.4
plt.figure(figsize = (12,6))
plt.bar([i - width / 2 for i in x], secondary_df["Train_data"], width=width, label="Training", color="blue")
plt.bar([i + width / 2 for i in x], secondary_df["Test_data"], width=width, label="Test", color="darkgreen")
plt.xticks(x, classes)
plt.xlabel("Secondary Structure Class")
plt.ylabel("Count")
plt.title("Secondary Structure Distribution")
plt.legend()
plt.tight_layout()
plt.savefig("Secondary_Structure_Distribution.tiff", format="tiff", dpi=300)
plt.show()