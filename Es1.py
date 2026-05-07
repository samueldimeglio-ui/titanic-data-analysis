import pandas as pd


# Caricamento del dataset e visualizzazione delle prime righe

df = pd.read_csv("titanic.csv")


print("ANALISI DEL DATABASE TITANIC")

# 1° Esercizio: visualizza prime 5 righe, ultime 5 righe, dimensioni del dataset,tipi di dato 
 # Domande: Quante righe e colonne ci sono? Quali colonne sono numeriche vs categoriche?
#Prima 5 righe
print("\n --> Prime 5 righe \n")
print(df[:5])

#Ultime 5 righe
print("\n --> Ultime 5 righe\n")
print(df[-5:])

#Dimensioni del dataset
print("\n --> Dimensioni dataset\n")
rows,cols = df.shape
print(f"Colonne: {cols} - Rows: {rows}")

#Tipo di dati 
print("\n --> Tipi di dati\n")
print(df.dtypes)

#Quali sono categoriche e quali numeriche?
str_columns = df.select_dtypes(include=["str"]).columns
num_columns = df.select_dtypes(include=["float64","int64"]).columns
print("\n --> Categoriche: ",list(str_columns))
print("\n --> Numeriche: ", list(num_columns),"\n")

# 2° Esercizio: Conta i valori mancanti per ogni colonna, Calcola la percentuale di missing
# Domande: Quali colonne hanno più missing? Secondo te, perché proprio quelle?

#Dati mancanti per colonna
missing_value = df.isnull().sum()
print(missing_value)

#Percentuale missing per colonna
perc_missing = (df.isnull().sum())/(len(df))*100
print(perc_missing)

#Colonna con più missing
print("\n --> Colonna con più missing: ", missing_value.idxmax(), ". Mancano: ", max(missing_value))

#3° Esercizio: Seleziona solo i passeggeri di prima classe (Pclass == 1), poi 
# solo donne (Sex == 'female') donne in prima classe
# Domande: Quante sono le donne in prima classe? Qual è la loro età media?

#Passeggeri in prima classe

first_class_pass = df[df['Pclass']==1]
print("\n --> I passeggeri in prima classe eranoo: ",len(first_class_pass))

#passeggeri donna in prima classe 
women_first_class = df[(df['Pclass']==1) & (df['Sex']=='female')]
print("\n --> In prima classe c'erano ", len(women_first_class), " donne")

#eta media delle donne in prima classe

average_age_of_women = df.loc[((df['Pclass']==1) & (df['Sex']=='female')),'Age'].mean()
print("\n --> L'età media delle donne in prima classe è: ", average_age_of_women)

#4. Analisi semplice (groupby)
#Calcola:
# tasso di sopravvivenza totale
# tasso di sopravvivenza per sesso
# tasso di sopravvivenza per classe
# Domande:
# Chi ha più probabilità di sopravvivere?
# Il sesso o la classe sembra più determinante?

survived_tax = df['Survived'].mean()
print("\n --> Il tasso di sopravvivenza totale è: ", survived_tax*100)

surviver_tax_for_sex = df.groupby('Sex')['Survived'].mean()
print("\n --> Il tasso di sopravvivenza per sesso: ", surviver_tax_for_sex*100)

surviver_tax_for_class = df.groupby('Pclass')['Survived'].mean()
print("\n --> Il tasso di sopravvivenza per classe: ", surviver_tax_for_class*100)
print("\n --> Risulta più determinanante il sesso, le donne sono sopravvissute al 74%")

# 5. Feature engineering base 
# Crea nuove colonne:
# FamilySize = SibSp + Parch + 1
# IsAlone = 1 se FamilySize == 1, altrimenti 0
# Domande: 
# Chi sopravvive di più: chi è solo o chi viaggia in famiglia?

#creo nuova colonna
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize']==1).astype(int) #se family size = 1 allora è solo

survived_tax_alone = df.groupby('IsAlone')['Survived'].mean()
print("\n --> Tasso di sopravvivenza per soli o accompagnati: ", survived_tax_alone*100)



# 6. Gestione missing (pratica reale)
# Riempi: 
# Age con la media o mediana
# Embarked con il valore più frequente
# Poi verifica: Ci sono ancora missing?

df['Age'] = df['Age'].fillna(df["Age"].mean())
print("\n --> I valori mancanti in Age ora sono: ", df['Age'].isnull().sum())


df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
print("\n --> I valori mancanti in Embarked ora sono: ", df['Embarked'].isnull().sum())
#Nessun missing 


# 7. Ordinamento e ranking 
# Trova: 
# i 10 passeggeri più anziani
# i 10 più giovani
# Domande:
# I più anziani sopravvivono meno? 

#10 oldest passengers
print('\n --> Età e nome dei dieci passeggeri più anziani')
print(df.sort_values(by = 'Age', ascending = False)[['Age','Name']].head(10))

#10 youngest passegners
print('\n --> Età e nome dei dei dieci passeggeri più giovani')
print(df.sort_values(by = 'Age')[['Age','Name']].head(10))


# 8. Bonus (livello intermedio)
# Crea una colonna AgeGroup:
# bambino (<12)
# adulto (12–60)
# anziano (>60) 
# Poi: calcola il tasso di sopravvivenza per gruppo

df['AgeGroup'] = df['Age'].apply(lambda x:
                                 'unknown' if pd.isna(x) else
                                 ('bambino' if x<12 else ('adulto' if x <= 60 else 'anziano')))
print('\n --> Tasso di sopravvivenza per età: ',df.groupby('AgeGroup')['Survived'].mean()*100)