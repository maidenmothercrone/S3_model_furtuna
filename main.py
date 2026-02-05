import numpy
import pandas
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.preprocessing import StandardScaler


#A1:
def cerinta1():
    #citire date
    diversitate_df = pandas.read_csv('data_in/Diversitate.csv')
    coduri_df = pandas.read_csv('data_in/Coduri_Localitati.csv')

    #lista ani cu cel putin o valoare 0
    ani_coloane=[col for col in diversitate_df.columns if col not in ['Siruta', 'Localitate']]

    #filtram localitatile cu cel putin un an cu diversitate 0
    localitati_zero = diversitate_df[(diversitate_df[ani_coloane]==0).any(axis=1)].copy()

    coloane_output = ['Siruta', 'Localitate'] + ani_coloane
    rezultat = localitati_zero[coloane_output].copy()
    rezultat = rezultat.rename(columns={'Localitate': 'City'})

    rezultat.to_csv('data_out/Cerinta1.csv', index=False)
    return diversitate_df, coduri_df

#A2:
def cerinta2(diversitate_df, coduri_df):
    df_complet = pandas.merge(diversitate_df, coduri_df, on='Siruta')

    #eliminam coloane de identificare
    ani_coloane = ['2008','2009','2010','2011','2012','2013','2014','2015','2016','2017','2018','2019','2020','2021']

    #calculare medie pt fiecare localitate
    df_complet['Diversitate_Medie'] = df_complet[ani_coloane].mean(axis=1)

    #pt fiecare judet gasim localitatea cu media maxima
    rezultate =[]

    for judet in df_complet['Judet'].unique():
        df_judet = df_complet[df_complet['Judet']==judet].dropna()
        if len(df_judet)==0:
            continue

        #gasim indexul cu val maxima a diversitatii medii
        idx_max = df_judet['Diversitate_Medie'].idxmax()
        localitate_max = df_judet.loc[idx_max]

        rezultate.append({
            'Judet': judet,
            'Localitate': localitate_max['Localitate_x'],
            'Diversitate_Medie': localitate_max['Diversitate_Medie']
        })

    rezultat_df = pandas.DataFrame(rezultate)
    rezultat_df.to_csv('data_out/Cerinta2.csv', index=False)
    return df_complet

#B1: Analiza factoriala

def analiza_factoriala(df_complet):
    ani_coloane = ['2008','2009','2010','2011','2012','2013','2014','2015','2016','2017','2018','2019','2020','2021']
    df_analiza = df_complet[ani_coloane].dropna()

    if len(df_analiza)<2:
        return None

    scaler  = StandardScaler()
    data_scaled = scaler.fit_transform(df_analiza)

    #det nr optim de factori folosind criteriul Kaiser (valori proprii > 1)
    pca = PCA()
    pca.fit(data_scaled)

    valori_proprii = pca.explained_variance_
    num_factori = sum(valori_proprii > 1)

    if num_factori == 0:
        num_factori = 2

    fa = FactorAnalysis(n_components=num_factori, rotation='varimax', random_state=42)
    fa.fit(data_scaled)

    #calculare variantei factorilor, in fa nu avem varianta explicata direct ca in pca si trebuie calculata manual
    factor_scores = fa.transform(data_scaled)

    #varianta explicata de fiecare factor
    varianta_factori = numpy.var(factor_scores, axis=0)
    varianta_totala = numpy.sum(varianta_factori)
    procent_varianta = (varianta_factori/varianta_totala) * 100
    procent_cumulat = numpy.cumsum(procent_varianta)

    #creare tabel cu varianta
    tabel_varianta = pandas.DataFrame({
        'Factor': [f'Factor_{i+1}' for i in range(num_factori)],
        'Varianta': varianta_factori,
        'Procent_Varianta': procent_varianta,
        'Procent_Cumulat': procent_cumulat
    })
    tabel_varianta.to_csv('data_out/Varianta.csv', index=None)
    return tabel_varianta


def main():
    diversitate_df, coduri_df = cerinta1()
    df_complet = cerinta2(diversitate_df, coduri_df)
    tabel_varianta = analiza_factoriala(df_complet)

if __name__ == '__main__':
    main()