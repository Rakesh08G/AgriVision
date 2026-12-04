"""Structured crop disease management guidance for the 15 supported classes."""

DISEASE_GUIDANCE = {
    "Apple___Apple_scab": {
        "pathogen": "Venturia inaequalis (Fungus)",
        "symptoms": "Olive-green to dark brown velvety lesions on leaves and fruit; severe infection causes premature leaf drop.",
        "prevention": [
            "Rake and destroy fallen leaves after autumn leaf drop to reduce overwintering inoculum.",
            "Prune trees to improve canopy airflow and speed up foliage drying.",
            "Plant scab-resistant apple cultivars where feasible.",
        ],
        "management": [
            "Apply protective fungicides (e.g., captan or sulfur-based sprays) starting at green-tip stage during wet springs.",
            "Avoid overhead irrigation late in the day to limit leaf wetness duration.",
        ],
    },
    "Apple___Black_rot": {
        "pathogen": "Botryosphaeria obtusa (Fungus)",
        "symptoms": "Circular purple-bordered frog-eye leaf spots with tan centers; cankers on branches and firm rot on fruit.",
        "symptoms_note": "Often spreads from mummified fruit and dead bark.",
        "prevention": [
            "Remove mummified fruits and prune out dead or cankered twigs during dormancy.",
            "Maintain tree vigor with balanced fertilization and proper pruning.",
        ],
        "management": [
            "Apply recommended broad-spectrum fungicides during early season petal fall and cover sprays.",
            "Sanitize pruning tools between cuts on infected wood.",
        ],
    },
    "Apple___Cedar_apple_rust": {
        "pathogen": "Gymnosporangium juniperi-virginianae (Fungus)",
        "symptoms": "Bright yellow-orange spots on upper leaf surfaces that develop tiny black dots and tube-like structures underneath.",
        "prevention": [
            "Remove nearby Eastern red cedar or juniper alternate hosts within a few hundred meters if practical.",
            "Select rust-resistant apple varieties.",
        ],
        "management": [
            "Apply protectant or systemic fungicides from pink-bud through petal fall when cedar galls release spores.",
        ],
    },
    "Apple___healthy": {
        "pathogen": "None detected",
        "symptoms": "Foliage shows uniform green coloration without necrotic spots, chlorotic halos, or fungal structures.",
        "prevention": [
            "Continue regular canopy scouting after rain events.",
            "Maintain balanced soil nutrition and drip irrigation.",
        ],
        "management": ["No chemical intervention required. Continue routine orchard hygiene."],
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "pathogen": "Cercospora zeae-maydis (Fungus)",
        "symptoms": "Rectangular tan-to-gray lesions bounded sharply by leaf veins; lesions coalesce under warm humid weather.",
        "prevention": [
            "Rotate corn with non-host crops such as soybean or wheat.",
            "Incorporate or manage infected crop residue through conservation tillage where appropriate.",
            "Choose hybrids with strong Gray Leaf Spot resistance ratings.",
        ],
        "management": [
            "Scout fields prior to tasseling; apply strobilurin/triazole fungicides if lesions reach upper ear leaves early.",
        ],
    },
    "Corn_(maize)___Common_rust_": {
        "pathogen": "Puccinia sorghi (Fungus)",
        "symptoms": "Small, elongated cinnamon-brown pustules scattered on both upper and lower leaf surfaces.",
        "prevention": [
            "Plant rust-resistant corn hybrids.",
            "Avoid late planting that exposes young foliage to peak wind-borne spore loads.",
        ],
        "management": [
            "Monitor cool, humid periods (16–23 °C); fungicide treatment is usually warranted only in susceptible sweet corn or seed corn.",
        ],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "pathogen": "Exserohilum turcicum (Fungus)",
        "symptoms": "Long, elliptical, cigar-shaped grayish-green to tan lesions (2.5–15 cm) along the leaf blade.",
        "prevention": [
            "Use resistant hybrids carrying Ht genes or polygenic resistance.",
            "Rotate away from continuous corn and reduce surface residue.",
        ],
        "management": [
            "Apply foliar fungicides between VT and R2 growth stages if disease threatens the ear leaf and upper canopy.",
        ],
    },
    "Corn_(maize)___healthy": {
        "pathogen": "None detected",
        "symptoms": "Healthy leaf blade with intact chlorophyll and no pustules or necrotic streaks.",
        "prevention": [
            "Maintain balanced nitrogen levels and weed control.",
            "Scout weekly during humid vegetative-to-tasseling stages.",
        ],
        "management": ["No treatment needed."],
    },
    "Grape___Black_rot": {
        "pathogen": "Guignardia bidwellii (Fungus)",
        "symptoms": "Reddish-brown circular leaf spots with dark borders and pinpoint black pycnidia; berries shrivel into black mummies.",
        "prevention": [
            "Remove shriveled fruit mummies and infected tendrils during winter pruning.",
            "Train vines and manage shoots for open airflow and sun exposure.",
        ],
        "management": [
            "Spray protectant fungicides from early shoot growth through 4 weeks post-bloom during rainy periods.",
        ],
    },
    "Grape___Esca_(Black_Measles)": {
        "pathogen": "Phaeoacremonium / Phaeomoniella complex (Fungal trunk pathogens)",
        "symptoms": "Interveinal tiger-stripe yellowing and reddish-brown necrosis on leaves; dark spotting on berries.",
        "prevention": [
            "Protect large pruning wounds with wound sealants or biological trichoderma pastes.",
            "Prune during dry weather and remove dead cordons/trunks promptly.",
        ],
        "management": [
            "No curative foliar spray exists; mark affected vines, remove severely declining trunks, and retrain healthy suckers if possible.",
        ],
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "pathogen": "Pseudocercospora vitis (Fungus)",
        "symptoms": "Irregular dark brown to dull red lesions on older leaves with indistinct margins, leading to premature defoliation.",
        "prevention": [
            "Improve trellis ventilation and avoid excessive vine vigor.",
            "Clear fallen infected leaves after harvest.",
        ],
        "management": [
            "Apply copper-based or registered foliar fungicides if mid-season defoliation begins progressing up the canopy.",
        ],
    },
    "Grape___healthy": {
        "pathogen": "None detected",
        "symptoms": "Healthy grapevine foliage with no interveinal scorching or fungal spotting.",
        "prevention": [
            "Continue canopy management and leaf pulling around fruiting zones.",
        ],
        "management": ["No treatment needed."],
    },
    "Potato___Early_blight": {
        "pathogen": "Alternaria solani (Fungus)",
        "symptoms": "Dark brown lesions with concentric target-board rings on older lower leaves, often bordered by yellow halos.",
        "prevention": [
            "Practice 2–3 year crop rotation with non-solanaceous crops.",
            "Avoid nitrogen deficiency and drought stress, which accelerate early blight.",
        ],
        "management": [
            "Apply protectant fungicides (chlorothalonil or mancozeb) or targeted Alternaria products once lesions appear on lower foliage.",
        ],
    },
    "Potato___Late_blight": {
        "pathogen": "Phytophthora infestans (Oomycete)",
        "symptoms": "Water-soaked dark green-to-brown blotches expanding rapidly; white cottony sporulation on leaf undersides in high humidity.",
        "prevention": [
            "Plant certified disease-free seed tubers and destroy volunteer potato piles.",
            "Avoid overhead watering in cool, humid weather and hill rows well to protect tubers.",
        ],
        "management": [
            "Act immediately: late blight spreads explosively. Apply oomycete-specific fungicides and isolate or destroy heavily infected hotspots.",
        ],
    },
    "Potato___healthy": {
        "pathogen": "None detected",
        "symptoms": "Vigorous green potato leaflets free from concentric rings or water-soaked blight lesions.",
        "prevention": [
            "Continue monitoring during cool, wet periods favorable for Phytophthora.",
        ],
        "management": ["No treatment needed."],
    },
}
