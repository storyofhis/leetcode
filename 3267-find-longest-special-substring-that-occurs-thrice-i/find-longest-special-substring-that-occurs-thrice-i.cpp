class Solution {
// s = "xxxx"
// frequency of "x" = 4
// frequency of "xx" = 3 -> longest substring with frequency at least 3
// frequency of "xxx" = 2
// frequency of "xxxx" = 1
public:
    int maximumLength(string s) {
        vector<vector<int>> frequency(26, vector<int>(s.size() + 1, 0));
        char previousCharacter = s[0];
        int substringLength = 1;

        frequency[s[0] - 'a'][1] = 1;
        int ans = -1;

        for (int i = 1; i < s.size(); i++) {
            char currChar = s[i];
            if (currChar == previousCharacter) { // if the current is equal to the prev -> add it to the map and increment the substring length;
                substringLength++;
                frequency[currChar - 'a'][substringLength] += 1;
            } else { // othewise, reset substring length to 1
                previousCharacter = currChar;
                substringLength = 1;
                frequency[currChar - 'a'][substringLength] += 1;
            }
        }

        // calculate the cumulative sum from the end for every character and find the maximum possible answer
        for (int i = 0; i < 26; i++) {
            for (int len = s.size() - 1; len >= 1; len--) {
                frequency[i][len] += frequency[i][len+1];
                if (frequency[i][len] >= 3) {
                    ans = max(ans, len);
                    break;
                }
            }
        }
        return ans;
    }
};