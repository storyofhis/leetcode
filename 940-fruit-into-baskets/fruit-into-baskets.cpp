class Solution {
    // [1,2,1,3]
public:
    int totalFruit(vector<int>& fruits) {
        unordered_map<int, int> basket;
        int left = 0, ans = 0;

        for (int right = 0; right < fruits.size(); right++) {
            basket[fruits[right]]++;

            // basket = { 1: 2, 2: 1, 3: 1 }   // size 3, terlalu banyak
            while(basket.size() > 2) { // lebih dari 2 jenis -> geser left
                basket[fruits[left]]--; // {1: 1, 2: 1, 3: 1}. // {1: 1, 2: 0, 3: 1}.
                if (basket[fruits[left]] == 0) basket.erase(fruits[left]); // Nilainya nol, jadi erase(2) menghapusnya: {1: 1, 3: 1}.
                left++; // 1
            }

            ans = max(ans, right - left + 1); // bandingkan panjang window
        }

        return ans;
    }
};

// fruits[i] != fruits[right] -> count += 1 -> karena hitung different nya
// max different nya 2 -> nanti bandingin aja length left right nya + 1 gitu gk?