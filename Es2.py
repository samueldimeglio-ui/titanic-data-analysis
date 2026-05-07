import pandas as pd

df = pd.read_csv("titanic.csv")

#calcolare il tasso di sopavvivenza per gruppo
comb_surv = df.groupby(['Sex','Pclass'])['Survived'].mean().round(2)
print(f"\n--> Combined tax of survival with sex and P class: {comb_surv*100}")
print("\n We can see that fist class female have a tax of survival of 97%, instead first class men have 37%")
print("This mean that women have an higher tax of survival, so the most secure case is first class women.")

#New column with age division
#buit fisrt we have to manage missing value in age column
df['Age'] = df['Age'].fillna(df['Age'].median())
#metto la mediana delle due eta, suddiviso per uomo e donna
df["Age"] = df["Age"].fillna(df.groupby("Sex")["Age"].transform("median"))

df['age_group'] = df['Age'].apply(lambda a: 'kid' if a < 12 else ('teenager' if a < 20 else('adult' if a < 60 else 'elderly')))
surv_tax_for_age_group = df.groupby(['age_group','Sex'])['Survived'].mean().round(2)
print(f"\n--> Tax of survival for Sex and Age group:\n{surv_tax_for_age_group*100}")

#Relazione prezzo sopravvivenza
df["FareGroup"] = pd.qcut(df["Fare"], 3)
comb_surv_fare = df.groupby('FareGroup')['Survived'].mean().round(2)
print(f"\n--> Relation between price and survival:\n{comb_surv_fare*100}")

#Combinazione dimensioni famiglia e sopravvivenza 
df['num_person_fam'] = df['SibSp'] + df['Parch'] + 1
df['dim_fam'] = df['num_person_fam'].apply(lambda f: 'solo' if f<=1 else ('Famiglia piccola' if f<=4 else 'Famiglia grande'))
surv_dim_fam = df.groupby(['dim_fam'])['Survived'].mean().round(2)
print(f"\n--> Survival relation with family dimension: {surv_dim_fam}")


#l'ultima correlazione la vediamo con la cabina
df['Deck'] = df['Cabin'].str[0]
#con str[0] seleziono la prima lettera della stringa 
#ora devo correlare deck a survival come per le altre variabili 

surv_deck = df.groupby('Deck')['Survived'].mean().round(2)
print(f"\n--> Survival tax with Deck is:\n{surv_deck*100} ")

#we can see that from deck B,D and E th tax of survivak is higher than other, so we can say that 
#passenger from these deck had more chanche of survival