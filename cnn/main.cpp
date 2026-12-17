// Section 6 (suite) : objets 3D decrits par 5 vues et un CNN pre-entraine (MobileNetV2)
// Le reseau n'est pas reentraine : il sert a "decrire" chaque vue (1280 valeurs).
// Les vues sont reunies par "view pooling", puis plus proche voisin (leave-one-out).
// Usage : LBP.exe [dossier_des_objets] [modele.onnx]   (par defaut : C:/GSO C:/modeles/mobilenetv2-12.onnx)

#include <opencv2/dnn.hpp>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

typedef std::vector<float> Descripteur;

const int NB_CLASSES = 5;
const int NB_VUES = 5;
const int NB_OBJETS = 21;  // par classe
const char* CLASSES[NB_CLASSES] = { "chaussure", "jouet", "bouteille", "sac", "boitier" };

// Retire le fond blanc, replace l'objet dans un carre blanc de 224 x 224 (taille du reseau).
cv::Mat preparer(const cv::Mat& bgr)
{
    cv::Mat gris, masque;
    cv::cvtColor(bgr, gris, cv::COLOR_BGR2GRAY);
    cv::threshold(gris, masque, 245, 255, cv::THRESH_BINARY_INV);
    const cv::Rect boite = cv::boundingRect(masque);
    const cv::Mat objet = boite.area() > 0 ? bgr(boite) : bgr;

    const int cote = std::max(objet.rows, objet.cols);
    cv::Mat carre(cote, cote, CV_8UC3, cv::Scalar(255, 255, 255)), resultat;
    objet.copyTo(carre(cv::Rect((cote - objet.cols) / 2, (cote - objet.rows) / 2, objet.cols, objet.rows)));
    cv::resize(carre, resultat, cv::Size(224, 224), 0, 0, cv::INTER_AREA);
    return resultat;
}

// Les 1280 valeurs juste avant la couche de classification (1000 classes ImageNet).
Descripteur decrire(cv::dnn::Net& reseau, const cv::Mat& bgr)
{
    cv::Mat rgb, flottant;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(flottant, CV_32FC3, 1.0 / 255.0);
    cv::subtract(flottant, cv::Scalar(0.485, 0.456, 0.406), flottant);  // normalisation ImageNet
    cv::divide(flottant, cv::Scalar(0.229, 0.224, 0.225), flottant);

    reseau.setInput(cv::dnn::blobFromImage(flottant));
    const cv::Mat sortie = reseau.forward("onnx_node!Reshape_103");  // apres le GlobalAveragePool
    Descripteur d(sortie.begin<float>(), sortie.end<float>());

    double norme = 0;  // longueur 1, pour comparer les directions
    for (float v : d) norme += v * v;
    norme = std::sqrt(norme);
    for (float& v : d) v = static_cast<float>(v / norme);
    return d;
}

enum Fusion { UNE_VUE, BOUT_A_BOUT, MAXIMUM, MOYENNE, NB_FUSIONS };
const char* NOMS[NB_FUSIONS] = { "1 vue (face)", "5 vues bout a bout", "5 vues : maximum", "5 vues : moyenne" };

Descripteur fusionner(const std::vector<Descripteur>& vues, Fusion f)
{
    if (f == UNE_VUE) return vues[2];

    Descripteur d;
    if (f == BOUT_A_BOUT)
    {
        for (const auto& v : vues) d.insert(d.end(), v.begin(), v.end());
        return d;
    }
    d = vues[0];
    for (size_t v = 1; v < vues.size(); ++v)
        for (size_t i = 0; i < d.size(); ++i)
            d[i] = f == MAXIMUM ? std::max(d[i], vues[v][i]) : d[i] + vues[v][i];  // view pooling
    if (f == MOYENNE)
        for (float& x : d) x /= vues.size();
    return d;
}

int main(int argc, char** argv)
{
    const std::string racine = argc > 1 ? argv[1] : "C:/GSO";
    const std::string modele = argc > 2 ? argv[2] : "C:/modeles/mobilenetv2-12.onnx";

    cv::dnn::Net reseau = cv::dnn::readNetFromONNX(modele);
    if (reseau.empty())
    {
        std::cerr << "Modele illisible : " << modele << '\n';
        return 1;
    }

    std::vector<std::vector<Descripteur>> parVue;  // parVue[objet][vue]
    std::vector<int> labels;
    for (int c = 0; c < NB_CLASSES; ++c)
        for (int n = 1; n <= NB_OBJETS; ++n)
        {
            std::vector<Descripteur> vues;
            for (int v = 0; v < NB_VUES; ++v)
            {
                const std::string fichier = cv::format("%s/%s/%s_%02d/%d.jpg",
                    racine.c_str(), CLASSES[c], CLASSES[c], n, v);
                const cv::Mat image = cv::imread(fichier, cv::IMREAD_COLOR);
                if (image.empty())
                {
                    std::cerr << "Image illisible : " << fichier << '\n';
                    return 1;
                }
                vues.push_back(decrire(reseau, preparer(image)));
            }
            parVue.push_back(vues);
            labels.push_back(c);
        }
    std::cout << parVue.size() << " objets, " << NB_VUES << " vues chacun (hasard : 20 %)\n\n";

    std::ofstream csv("resultats_section6_cnn.csv");
    csv << "Distance;Vues;Taille;Reconnaissance";
    for (int c = 0; c < NB_CLASSES; ++c) csv << ';' << CLASSES[c];
    csv << '\n';
    std::printf("Distance  Vues                Taille     Taux    chaussure jouet bouteille sac boitier  (bons sur %d)\n",
                NB_OBJETS);

    for (int cosinus = 0; cosinus < 2; ++cosinus)
        for (int f = 0; f < NB_FUSIONS; ++f)
        {
            std::vector<Descripteur> base;
            for (const auto& d : parVue) base.push_back(fusionner(d, static_cast<Fusion>(f)));

            int bons[NB_CLASSES] = { 0 };
            int total = 0;
            for (size_t t = 0; t < base.size(); ++t)
            {
                double meilleur = 0;
                int predit = -1;
                for (size_t e = 0; e < base.size(); ++e)
                {
                    if (e == t) continue;
                    double dist = 0, produit = 0, nt = 0, ne = 0;
                    for (size_t i = 0; i < base[t].size(); ++i)
                    {
                        dist += std::abs(base[t][i] - base[e][i]);
                        produit += base[t][i] * base[e][i];
                        nt += base[t][i] * base[t][i];
                        ne += base[e][i] * base[e][i];
                    }
                    if (cosinus) dist = 1.0 - produit / std::sqrt(nt * ne);  // 0 = meme direction
                    if (predit < 0 || dist < meilleur) { meilleur = dist; predit = labels[e]; }
                }
                if (predit == labels[t]) { ++bons[predit]; ++total; }
            }

            const double taux = 100.0 * total / base.size();
            const char* distance = cosinus ? "cosinus" : "SAD";
            const int taille = static_cast<int>(base[0].size());
            std::printf("%-9s %-19s %6d  %6.2f %%  %9d %5d %9d %3d %7d\n", distance, NOMS[f], taille, taux,
                        bons[0], bons[1], bons[2], bons[3], bons[4]);
            csv << distance << ';' << NOMS[f] << ';' << taille << ';' << taux;
            for (int c = 0; c < NB_CLASSES; ++c) csv << ';' << bons[c];
            csv << '\n';
        }
    return 0;
}
