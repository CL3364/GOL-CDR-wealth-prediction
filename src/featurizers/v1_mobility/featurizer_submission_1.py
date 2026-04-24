
#------ YOUR FEATURIZER HERE ----------
import numpy as np

class Featurizer:

    def name(self):
        return 'n_significant_places'

    def featurize(
        self,
        cdr=None,
        mobile_money=None,
        mobile_data=None,
        recharges=None,
        antennas=None,
        shapefiles=None
    ):
        antenna_coords = antennas.set_index("antenna_id")[["latitude", "longitude"]]

        cdr_loc = cdr.merge(antenna_coords, left_on="caller_antenna_id", right_index=True, how="left")
        cdr_loc = cdr_loc.dropna(subset=["latitude", "longitude"])

        def count_significant_places(group):
            # Count distinct ~1.1km grid cells a user made calls from.
            # Rounding to 2 decimal places snaps nearby antennas into the same cell
            # (0.01 deg ~ 1.1 km), suppressing noise from antennas in the same neighborhood.
            #
            # Example — User A (low mobility):
            #   call 1: (6.1234, 1.2145) -> rounded (6.12, 1.21)  # home area
            #   call 2: (6.1267, 1.2189) -> rounded (6.13, 1.22)  # same neighborhood
            #   call 3: (6.1201, 1.2111) -> rounded (6.12, 1.21)  # home area again
            #   => 2 distinct grid cells
            #
            # Example — User B (high mobility):
            #   call 1: (6.1234, 1.2145) -> rounded (6.12, 1.21)  # home
            #   call 2: (6.3501, 1.1899) -> rounded (6.35, 1.19)  # work
            #   call 3: (6.8012, 0.9944) -> rounded (6.80, 0.99)  # market town
            #   call 4: (6.9901, 1.4411) -> rounded (6.99, 1.44)  # city visit
            #   => 4 distinct grid cells
            #
            # Wealthier users tend to have higher counts (traders, professionals
            # travel to markets/offices/cities), while subsistence farmers stay local.
            unique_locs = group[["latitude", "longitude"]].drop_duplicates().values
            rounded = np.round(unique_locs * 100) / 100  # ~1.1km grid cells
            return len(set(map(tuple, rounded)))

        feat_places = cdr_loc.groupby("caller_msisdn").apply(count_significant_places, include_groups=False)
        feat_places = feat_places.to_frame("n_significant_places")
        feat_places.index.name = "phone_number"

        return feat_places
